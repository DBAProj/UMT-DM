import torch
import torch.nn as nn
import torch.nn.functional as F

#Basic block

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.Relu(inplace=True),
            nn.conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.Relu(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)
    

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.maxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)
    
    def forward(self, x):
        return self.conv(self.pool(x))

        
class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)
    
    def forward(self, x, skip):
        x = self.up(x)
        if x.size(-1) != skip.size(-1) or x.size(-2) != skip.size(-2):
            x = F.interpolate(x, size=skip.shape[-2:], mode ='bilinear', align-corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TaskSelfAttention(nn.Module):
    """Self-attention within a task over spatial tokens"""
    def __init__(self, in_ch, feat_dim, num_heads=4):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, feat_dim, kernel_size=1)
        self.attn = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        feat = self.proj(x)           # [B, feat_dim, H, W]
        feat = feat.flatten(2)        # [B, feat_dim, H*W]
        feat = feat.permute(0, 2, 1)  # [B, H*W, feat_dim]
        out, _ = self.attn(feat, feat, feat)
        out = out.mean(dim=1)         # [B, feat_dim]
        return out


class CrossTaskAttention(nn.Module):
    def __init__(self, feat_dim, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=num_heads, batch_first=True)
    
    def forward(self, feature_dict):
        task=list(feature_dict.keys())
        feats= torch.stack([feature_dict[t] for t in task], dim=1)
        out, _ = self.attn(feats, feats, feats)
        out_dict = {t: out[:, i, :] for i,t in enumerate(task)}
        return out_dict


class MultiTaskUNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=64, feat_dim=256, num_heads=4):
        super().__init__()

        # Encoder
        self.inc   = DoubleConv(in_ch, base_ch)
        self.down1 = Down(base_ch, base_ch * 2)
        self.down2 = Down(base_ch * 2, base_ch * 4)
        self.down3 = Down(base_ch * 4, base_ch * 8)

        # Bottleneck
        self.bot   = DoubleConv(base_ch * 8, base_ch * 16)

        # Decoder (stop earlier, not up to full res)
        self.up1   = Up(base_ch * 16, base_ch * 8)
        self.up2   = Up(base_ch * 8, base_ch * 4)
        feat_ch    = base_ch * 4   # final decoder output channel size

        # Task-specific self-attention encoders
        self.pose_attn   = TaskSelfAttention(feat_ch, feat_dim, num_heads)
        self.gaze_attn   = TaskSelfAttention(feat_ch, feat_dim, num_heads)
        self.drowsy_attn = TaskSelfAttention(feat_ch, feat_dim, num_heads)

        # Cross-task attention
        self.cross_attn = CrossTaskAttention(feat_dim, num_heads)

        # Final prediction heads
        self.pose_out   = nn.Linear(feat_dim, 3)   # yaw, pitch, roll
        self.gaze_out   = nn.Linear(feat_dim, 2)   # gaze vector
        self.drowsy_out = nn.Linear(feat_dim, 1)   # binary classification

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Bottleneck
        xb = self.bot(x4)

        # Decoder (reduced)
        x = self.up1(xb, x4)
        x = self.up2(x, x3)  # final shared feature map

        # Task self-attention
        pose_feat   = self.pose_attn(x)
        gaze_feat   = self.gaze_attn(x)
        drowsy_feat = self.drowsy_attn(x)

        # Cross-task attention
        feat_dict = {"pose": pose_feat, "gaze": gaze_feat, "drowsy": drowsy_feat}
        feat_dict = self.cross_attn(feat_dict)

        # Predictions
        pose_out   = self.pose_out(feat_dict["pose"])
        gaze_out   = self.gaze_out(feat_dict["gaze"])
        drowsy_out = self.drowsy_out(feat_dict["drowsy"])

        return {"pose": pose_out, "gaze": gaze_out, "drowsy": drowsy_out}