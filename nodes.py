"""
WanVideo Latent Splitter Node
用于分隔 WanVideo Sampler 输出的 latents
"""

class WanVideoLatentSplitter:
    """
    分隔 WanVideo Sampler 输出的 latents 沿时间维度
    输入一个 latent 和分割点,输出两个分隔的 latent 部分
    """
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "来自 WanVideo Sampler 的 latent 输出"}),
                "split_frame": ("INT", {
                    "default": 10, 
                    "min": 1, 
                    "max": 1000, 
                    "step": 1,
                    "tooltip": "在第几帧分割 (从1开始计数)"
                }),
            }
        }
    
    RETURN_TYPES = ("LATENT", "LATENT", "INT", "INT")
    RETURN_NAMES = ("latent_part1", "latent_part2", "part1_frames", "part2_frames")
    FUNCTION = "split_latents"
    CATEGORY = "WanVideo/utils"
    DESCRIPTION = "将 WanVideo Sampler 输出的 latents 沿时间维度分隔成两部分"

    def split_latents(self, samples, split_frame):
        """
        分隔 latents
        
        Args:
            samples: LATENT 字典,包含 "samples" 键
            split_frame: 分割点 (1-based index)
        
        Returns:
            tuple: (latent_part1, latent_part2, part1_frames, part2_frames)
        """
        # 获取实际的 latent tensor
        latent = samples["samples"]
        
        # latent shape: (batch, C, T, H, W) 或 (C, T, H, W)
        # 需要确定时间维度的位置
        if len(latent.shape) == 5:
            # shape: (batch, C, T, H, W)
            batch_size = latent.shape[0]
            time_dim = 2
            total_frames = latent.shape[time_dim]
        elif len(latent.shape) == 4:
            # shape: (C, T, H, W)
            batch_size = None
            time_dim = 1
            total_frames = latent.shape[time_dim]
        else:
            raise ValueError(f"Unexpected latent shape: {latent.shape}")
        
        # 验证分割点
        if split_frame < 1 or split_frame >= total_frames:
            raise ValueError(
                f"split_frame ({split_frame}) 必须在 1 到 {total_frames-1} 之间. "
                f"当前 latent 有 {total_frames} 帧"
            )
        
        # 分割 latent (使用 0-based index)
        split_idx = split_frame
        
        if len(latent.shape) == 5:
            # (batch, C, T, H, W)
            latent_part1 = latent[:, :, :split_idx, :, :]
            latent_part2 = latent[:, :, split_idx:, :, :]
        else:
            # (C, T, H, W)
            latent_part1 = latent[:, :split_idx, :, :]
            latent_part2 = latent[:, split_idx:, :, :]
        
        # 计算每部分的帧数
        part1_frames = split_idx
        part2_frames = total_frames - split_idx
        
        # 构建输出字典,保留原始 samples 中的其他信息
        output_part1 = samples.copy()
        output_part1["samples"] = latent_part1
        
        output_part2 = samples.copy()
        output_part2["samples"] = latent_part2
        
        # 如果有其他需要分割的字段,也进行处理
        # 例如 looped, end_image 等可能需要特殊处理
        if "looped" in samples:
            output_part1["looped"] = samples["looped"]
            output_part2["looped"] = samples["looped"]
        
        # end_image 通常只在最后一部分保留
        if "end_image" in samples:
            output_part1["end_image"] = None
            output_part2["end_image"] = samples["end_image"]
        
        print(f"[WanVideoLatentSplitter] 分割 latent:")
        print(f"  原始形状: {latent.shape}")
        print(f"  总帧数: {total_frames}")
        print(f"  分割点: 第 {split_frame} 帧")
        print(f"  Part1 形状: {latent_part1.shape} ({part1_frames} 帧)")
        print(f"  Part2 形状: {latent_part2.shape} ({part2_frames} 帧)")
        
        return (output_part1, output_part2, part1_frames, part2_frames)


class WanVideoLatentMultiSplitter:
    """
    将 WanVideo Sampler 输出的 latents 分隔成多个部分
    可以指定多个分割点
    """
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "来自 WanVideo Sampler 的 latent 输出"}),
                "num_splits": ("INT", {
                    "default": 2, 
                    "min": 2, 
                    "max": 10, 
                    "step": 1,
                    "tooltip": "分割成几部分"
                }),
            },
            "optional": {
                "split_frames": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "自定义分割点,用逗号分隔,例如: 10,20,30 (留空则均匀分割)"
                }),
            }
        }
    
    RETURN_TYPES = ("LATENT", "LATENT", "LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("part1", "part2", "part3", "part4", "split_info")
    FUNCTION = "split_latents"
    CATEGORY = "WanVideo/utils"
    DESCRIPTION = "将 latents 分隔成多个部分 (最多4部分)"

    def split_latents(self, samples, num_splits, split_frames=""):
        """
        分隔 latents 成多个部分
        """
        # 获取实际的 latent tensor
        latent = samples["samples"]
        
        # 确定时间维度
        if len(latent.shape) == 5:
            time_dim = 2
            total_frames = latent.shape[time_dim]
        elif len(latent.shape) == 4:
            time_dim = 1
            total_frames = latent.shape[time_dim]
        else:
            raise ValueError(f"Unexpected latent shape: {latent.shape}")
        
        # 解析分割点
        if split_frames.strip():
            # 使用自定义分割点
            split_indices = [int(x.strip()) for x in split_frames.split(",")]
            split_indices = sorted(split_indices)
        else:
            # 均匀分割
            frames_per_part = total_frames // num_splits
            split_indices = [frames_per_part * i for i in range(1, num_splits)]
        
        # 验证分割点
        for idx in split_indices:
            if idx < 1 or idx >= total_frames:
                raise ValueError(f"分割点 {idx} 超出范围 [1, {total_frames-1}]")
        
        # 添加起始和结束点
        split_indices = [0] + split_indices + [total_frames]
        
        # 分割 latent
        parts = []
        for i in range(len(split_indices) - 1):
            start = split_indices[i]
            end = split_indices[i + 1]
            
            if len(latent.shape) == 5:
                part = latent[:, :, start:end, :, :]
            else:
                part = latent[:, start:end, :, :]
            
            output_part = samples.copy()
            output_part["samples"] = part
            
            # 只在最后一部分保留 end_image
            if "end_image" in samples:
                output_part["end_image"] = samples["end_image"] if i == len(split_indices) - 2 else None
            
            parts.append(output_part)
        
        # 构建信息字符串
        info_lines = [f"总帧数: {total_frames}"]
        for i, part in enumerate(parts):
            frames = part["samples"].shape[time_dim]
            info_lines.append(f"Part{i+1}: {frames} 帧")
        split_info = "\n".join(info_lines)
        
        print(f"[WanVideoLatentMultiSplitter] 分割成 {len(parts)} 部分:")
        print(split_info)
        
        # 填充到4个输出 (不足的用 None)
        while len(parts) < 4:
            parts.append(None)
        
        return (parts[0], parts[1], parts[2], parts[3], split_info)


# ComfyUI 节点注册
NODE_CLASS_MAPPINGS = {
    "WanVideoLatentSplitter": WanVideoLatentSplitter,
    "WanVideoLatentMultiSplitter": WanVideoLatentMultiSplitter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanVideoLatentSplitter": "WanVideo Latent 分隔器",
    "WanVideoLatentMultiSplitter": "WanVideo Latent 多重分隔器",
}
