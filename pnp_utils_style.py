
import torch
import os
import torch.nn.functional as F


def fast_kmeans_prototypes(k, v, num_clusters=32, num_iters=5):
    """
    高效的纯张量 K-Means 聚类，用于在 GPU 上极速提取风格原型。
    参数:
        k: 风格图像的 Key 张量, 形状 [B, HW, C]
        v: 风格图像的 Value 张量, 形状 [B, HW, C]
        num_clusters: 原型数量 N (建议 16~64)
        num_iters: 迭代次数 (在特征流形中 5 次通常已收敛且足够稳定)
    返回:
        k_proto, v_proto: 提取出的风格原型, 形状 [B, N, C]
    """
    b, hw, c = k.shape
    
    # 初始化聚类中心：从 HW 个 Token 中随机不重复采样 N 个作为初始原型
    # 为了保证批次内同步采样，生成随机索引
    idx = torch.randperm(hw, device=k.device)[:num_clusters]
    k_centroids = k[:, idx, :]  # [B, N, C]
    
    for _ in range(num_iters):
        # 计算所有 Token 与当前聚类中心的距离: [B, HW, N]
        dists = torch.cdist(k, k_centroids)
        # 获取每个 Token 的归属标签: [B, HW]
        labels = dists.argmin(dim=-1)
        
        # 将标签转换为 One-Hot 编码: [B, HW, N] -> 并转置为 [B, N, HW]
        labels_onehot = F.one_hot(labels, num_classes=num_clusters).to(k.dtype).transpose(1, 2)
        
        # 统计每个簇包含的 Token 数量: [B, N, 1]
        cluster_count = labels_onehot.sum(dim=-1, keepdim=True)
        cluster_count = torch.clamp(cluster_count, min=1e-5) # 防止除零异常
        
        # 聚合更新 K 的聚类中心: (B, N, HW) @ (B, HW, C) -> [B, N, C]
        k_centroids = torch.bmm(labels_onehot, k) / cluster_count
        
    # 基于 K 空间形成的聚类划分（语义划分），对 V 进行同样的加权聚合
    # 注意：必须使用 K 的划分来聚合 V，以保证特征查询的一致性
    v_centroids = torch.bmm(labels_onehot, v) / cluster_count
    
    return k_centroids, v_centroids


def register_time(model, t):
    # conv_module = model.unet.up_blocks[1].resnets[1]
    # setattr(conv_module, 't', t)
    res_dict = {0: [0,1,2], 1: [0, 1, 2], 2: [0, 1, 2], 3: [0, 1, 2]}
    for res in res_dict:
        for block in res_dict[res]:
            conv_module = model.unet.up_blocks[res].resnets[block]
            setattr(conv_module, 't', t)
    down_res_dict = {0: [0, 1], 1: [0, 1], 2: [0, 1]}
    up_res_dict = {1: [0, 1, 2], 2: [0, 1, 2], 3: [0, 1, 2]}
    for res in up_res_dict:
        for block in up_res_dict[res]:
            module = model.unet.up_blocks[res].attentions[block].transformer_blocks[0].attn1
            setattr(module, 't', t)
    for res in down_res_dict:
        for block in down_res_dict[res]:
            module = model.unet.down_blocks[res].attentions[block].transformer_blocks[0].attn1
            setattr(module, 't', t)
    module = model.unet.mid_block.attentions[0].transformer_blocks[0].attn1
    setattr(module, 't', t)


def load_source_latents_t(t, latents_path):
    latents_t_path = os.path.join(latents_path, f'noisy_latents_{t}.pt')
    assert os.path.exists(latents_t_path), f'Missing latents at t {t} path {latents_t_path}'
    latents = torch.load(latents_t_path)
    return latents

def register_attention_control_efficient(model, injection_schedule):
    def sa_forward(self):
        to_out = self.to_out
        if type(to_out) is torch.nn.modules.container.ModuleList:
            to_out = self.to_out[0]
        else:
            to_out = self.to_out

        def forward(
            x, 
            encoder_hidden_states=None, 
            attention_mask=None,
        ):
            batch_size, sequence_length, dim = x.shape
            h = self.heads

            is_cross = encoder_hidden_states is not None
            encoder_hidden_states = encoder_hidden_states if is_cross else x

            # 动态获取总 batch 大小，完美适配有无 CFG 的场景
            total_batch = x.shape[0]
            # 【修改】由于 batch_size 扩展为 4，基准大小按 4 切分
            source_batch_size = int(total_batch // 4)

            # 如果是交叉注意力层，不干涉，走标准的前向传播
            if is_cross:
                q = self.to_q(x)
                k = self.to_k(encoder_hidden_states)
                v = self.to_v(encoder_hidden_states)
                q = self.head_to_batch_dim(q)
                k = self.head_to_batch_dim(k)
                v = self.head_to_batch_dim(v)
                sim = torch.einsum("b i d, b j d -> b i j", q, k) * self.scale
                attn = sim.softmax(dim=-1)
                out = torch.einsum("b i j, b j d -> b i d", attn, v)
                out = self.batch_to_head_dim(out)
                return to_out(out)
            
            # =================================================================
            # 自注意力核心：全阶段执行【残差全局结构锚定机制】
            # =================================================================
            q_all = self.to_q(x)
            k_all = self.to_k(encoder_hidden_states)
            v_all = self.to_v(encoder_hidden_states)

            # 精准拆分 4 个并行分支的特征矩阵
            # 索引: 0=Content参考图, 1=Style参考图, 2=Target无条件, 3=Target条件
            q_content = q_all[0:source_batch_size]
            k_content = k_all[0:source_batch_size]
            v_content = v_all[0:source_batch_size]

            q_style = q_all[source_batch_size:2*source_batch_size]
            k_style = k_all[source_batch_size:2*source_batch_size]
            v_style = v_all[source_batch_size:2*source_batch_size]

            q_uncond = q_all[2*source_batch_size:3*source_batch_size]
            v_uncond = v_all[2*source_batch_size:3*source_batch_size]

            q_cond = q_all[3*source_batch_size:]
            v_cond = v_all[3*source_batch_size:]

            # -------------------------------------------------
            # 轨道 1：计算 Content 和 Style 两个参考分支自身的输出
            # -------------------------------------------------
            # Content 参考分支输出
            q_c_head = self.head_to_batch_dim(q_content)
            k_c_head = self.head_to_batch_dim(k_content)
            v_c_head = self.head_to_batch_dim(v_content)
            sim_c = torch.einsum("b i d, b j d -> b i j", q_c_head, k_c_head) * self.scale
            attn_c = sim_c.softmax(dim=-1)
            out_content_ref = torch.einsum("b i j, b j d -> b i d", attn_c, v_c_head)
            out_content_ref = self.batch_to_head_dim(out_content_ref)

            # Style 参考分支输出
            q_s_head = self.head_to_batch_dim(q_style)
            k_s_head = self.head_to_batch_dim(k_style)
            v_s_head = self.head_to_batch_dim(v_style)
            sim_s = torch.einsum("b i d, b j d -> b i j", q_s_head, k_s_head) * self.scale
            out_style_ref = torch.einsum("b i j, b j d -> b i d", sim_s.softmax(dim=-1), v_s_head)
            out_style_ref = self.batch_to_head_dim(out_style_ref)

            # -------------------------------------------------
            # 轨道 2：提取无空间拓扑的艺术风格原型
            # -------------------------------------------------
            num_prototypes = 32  # 原型超参数 N
            k_proto, v_proto = fast_kmeans_prototypes(k_style, v_style, num_clusters=num_prototypes)
            k_proto_head = self.head_to_batch_dim(k_proto)
            v_proto_head = self.head_to_batch_dim(v_proto)

            # -------------------------------------------------
            # 轨道 3：双轨计算并融合 Target 两个生成分支的输出
            # -------------------------------------------------
            # 设定超参数：结构锚定因子 beta (建议在 0.1~0.2 之间消融，此处设为 0.15)
            beta = 0.60 

            # —— (A) Target 无条件分支融合 ——
            # 路径一：内容拓扑自注意力锚定路径 Attn(Q_content, K_content, V_uncond)
            v_uncond_head = self.head_to_batch_dim(v_uncond)
            out_uncond_content = torch.einsum("b i j, b j d -> b i d", attn_c, v_uncond_head)
            out_uncond_content = self.batch_to_head_dim(out_uncond_content)
            # 路径二：无空间拓扑艺术原型风格注入路径 Attn(Q_uncond, K_proto, V_proto)
            q_uncond_head = self.head_to_batch_dim(q_uncond)
            sim_uncond_style = torch.einsum("b i d, b j d -> b i j", q_uncond_head, k_proto_head) * self.scale
            out_uncond_style = torch.einsum("b i j, b j d -> b i d", sim_uncond_style.softmax(dim=-1), v_proto_head)
            out_uncond_style = self.batch_to_head_dim(out_uncond_style)
            # 双轨加权线性融合
            out_uncond = beta * out_uncond_content + (1.0 - beta) * out_uncond_style

            # —— (B) Target 条件分支融合 ——
            # 路径一：内容拓扑自注意力锚定路径 Attn(Q_content, K_content, V_cond)
            v_cond_head = self.head_to_batch_dim(v_cond)
            out_cond_content = torch.einsum("b i j, b j d -> b i d", attn_c, v_cond_head)
            out_cond_content = self.batch_to_head_dim(out_cond_content)
            # 路径二：无空间拓扑艺术原型风格注入路径 Attn(Q_cond, K_proto, V_proto)
            q_cond_head = self.head_to_batch_dim(q_cond)
            sim_cond_style = torch.einsum("b i d, b j d -> b i j", q_cond_head, k_proto_head) * self.scale
            out_cond_style = torch.einsum("b i j, b j d -> b i d", sim_cond_style.softmax(dim=-1), v_proto_head)
            out_cond_style = self.batch_to_head_dim(out_cond_style)

            # 【Variant B (Ours) 可视化】：截获无拓扑原型的注意力图 ===========================================
            attn_proto = sim_cond_style.softmax(dim=-1)
            
            # 确保获取当前的 timestep (前面通过 register_time 注入了 self.t)
            t_val = self.t.item() if isinstance(self.t, torch.Tensor) else self.t
            
            # 【核心修改 1】：推迟到语义形成期 t <= 600 触发
            # 【Variant B (Ours) 可视化优化】：
            if sequence_length == 1024 and t_val <= 600 and not hasattr(self, 'has_saved_heatmap'):
                import matplotlib.pyplot as plt
                import numpy as np
                import os
                from scipy.ndimage import gaussian_filter # 引入高斯平滑
                
                attn_proto_mean = attn_proto.mean(dim=0)
                proto_variances = attn_proto_mean.var(dim=0)
                top_proto_idx = proto_variances.argmax().item()
                
                h_dim = int(np.sqrt(sequence_length))
                heatmap_1d = attn_proto_mean[:, top_proto_idx]
                heatmap_2d = heatmap_1d.view(h_dim, h_dim).cpu().detach().float().numpy()
                
                # 1. 截断极值并初步归一化
                heatmap_2d = np.clip(heatmap_2d, np.percentile(heatmap_2d, 5), np.percentile(heatmap_2d, 99))
                heatmap_2d = (heatmap_2d - heatmap_2d.min()) / (heatmap_2d.max() - heatmap_2d.min() + 1e-8)
                
                # 2. 数学反转：强制让“暗主体”发光
                heatmap_2d = 1.0 - heatmap_2d
                
                # 3. 高斯平滑：消除马赛克感，sigma 控制平滑程度 (0.8~1.0 为佳)
                heatmap_2d = gaussian_filter(heatmap_2d, sigma=0.8)
                
                # 4. 再次归一化以保证颜色映射饱满
                heatmap_2d = (heatmap_2d - heatmap_2d.min()) / (heatmap_2d.max() - heatmap_2d.min() + 1e-8)
                
                plt.figure(figsize=(6, 6))
                # 使用 magma 色图 (黑->紫->红->黄->白)，对比度极佳
                plt.imshow(heatmap_2d, cmap='magma') 
                plt.axis('off')
                plt.tight_layout()
                
                save_dir = "ablation_visualizations"
                os.makedirs(save_dir, exist_ok=True)
                plt.savefig(os.path.join(save_dir, 'ours_topology_free_attention.png'), bbox_inches='tight', pad_inches=0)
                plt.close()
                
                self.has_saved_heatmap = True

            # 双轨加权线性融合
            out_cond = beta * out_cond_content + (1.0 - beta) * out_cond_style

            # =================================================================
            # 拼回完整的 4-Batch 结果输出
            # =================================================================
            out = torch.cat([out_content_ref, out_style_ref, out_uncond, out_cond], dim=0)
            return to_out(out)
           
        return forward
    # we are injecting attention in blocks 4 - 11 of the decoder, 
    # so not in the first block of the lowest resolution
    res_dict = {1: [1, 2], 2: [0, 1, 2], 3: [0, 1, 2]}  
    for res in res_dict:
        for block in res_dict[res]:
            module = model.unet.up_blocks[res].attentions[block].transformer_blocks[0].attn1
            module.forward = sa_forward(module)
            setattr(module, 'injection_schedule', injection_schedule)


def register_conv_control_efficient(model, injection_schedule):
    def conv_forward(self):
        def forward(input_tensor, temb):
            hidden_states = input_tensor

            hidden_states = self.norm1(hidden_states)
            hidden_states = self.nonlinearity(hidden_states)

            if self.upsample is not None:
                # upsample_nearest_nhwc fails with large batch sizes. 
                # see https://github.com/huggingface/diffusers/issues/984
                if hidden_states.shape[0] >= 64:
                    input_tensor = input_tensor.contiguous()
                    hidden_states = hidden_states.contiguous()
                input_tensor = self.upsample(input_tensor)
                hidden_states = self.upsample(hidden_states)
            elif self.downsample is not None:
                input_tensor = self.downsample(input_tensor)
                hidden_states = self.downsample(hidden_states)

            hidden_states = self.conv1(hidden_states)

            if temb is not None:
                temb = self.time_emb_proj(self.nonlinearity(temb))[:, :, None, None]

            if temb is not None and self.time_embedding_norm == "default":
                hidden_states = hidden_states + temb

            hidden_states = self.norm2(hidden_states)

            if temb is not None and self.time_embedding_norm == "scale_shift":
                scale, shift = torch.chunk(temb, 2, dim=1)
                hidden_states = hidden_states * (1 + scale) + shift

            hidden_states = self.nonlinearity(hidden_states)

            hidden_states = self.dropout(hidden_states)
            hidden_states = self.conv2(hidden_states)

            if self.injection_schedule is not None and (self.t in self.injection_schedule or self.t == 1000):
                # 配合全新的 4-Batch 机制，将 Content(索引 0) 的残差卷积特征
                # 刚性注入到后两个 Target 分支 (索引 2 和 3) 中
                source_batch_size = int(hidden_states.shape[0] // 4)
                # inject unconditional
                hidden_states[2 * source_batch_size:3 * source_batch_size] = hidden_states[:source_batch_size]
                # inject conditional
                hidden_states[3 * source_batch_size:] = hidden_states[:source_batch_size]

            if self.conv_shortcut is not None:
                input_tensor = self.conv_shortcut(input_tensor)

            output_tensor = (input_tensor + hidden_states) / self.output_scale_factor

            return output_tensor

        return forward

    # conv_module = model.unet.up_blocks[1].resnets[1]
    # conv_module.forward = conv_forward(conv_module)
    # setattr(conv_module, 'injection_schedule', injection_schedule)
    
    res_dict = {1: [0, 1, 2], 2: [0, 1, 2]}
    for res in res_dict:
        for block in res_dict[res]:
            conv_module = model.unet.up_blocks[res].resnets[block]
    
            conv_module.forward = conv_forward(conv_module)
  
            setattr(conv_module, 'injection_schedule', injection_schedule)