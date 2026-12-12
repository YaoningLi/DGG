import math
import torch
import torch.nn as nn
from timm.models.layers import DropPath

import numpy as np

pairs_list = [[0, 1], [0, 2], [1,3], [2, 4], [3, 5], [4, 6], [5, 7], [5, 6], [6, 8], [7, 9], [8, 10],
        [9, 5], [10, 6], [11, 5], [11, 12], [11, 13], [12, 8],
        [12, 14], [13, 15], [14, 16], [15, 11],
        [16, 12]]

pairs = np.array(pairs_list)

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, PA=None):
        B, N, C = x.size()
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        if PA is not None:
            attn = nn.functional.normalize(attn + PA, p=1, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class trans(nn.Module):
    def __init__(self, cin, cout, frame=8, stride=1, num_heads=4, mlp_ratio=2., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(cin)
        self.spa_attn = Attention(
            cin, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        num_joint = 17 # bone_new4/6
        mask = torch.eye(num_joint)
        mask[pairs[:, 0], pairs[:, 1]] = 1
        mask[pairs[:, 1], pairs[:, 0]] = 1
        self.mask = nn.Parameter(mask, requires_grad=False)

        self.PA = nn.Parameter(torch.Tensor(num_heads, num_joint, num_joint), requires_grad=True)
        nn.init.constant_(self.PA, 1e-6)

        self.frame = frame
        self.stride = stride
        if stride > 1:
            self.pool = nn.MaxPool1d(stride, stride)
            self.conv = nn.Conv1d(2*cin, cin, 1)
        self.norm2 = norm_layer(cin)
        self.tem_attn = Attention(
            cin, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm3 = norm_layer(cin)
        mlp_hidden_dim = int(cin * mlp_ratio)
        self.mlp = Mlp(in_features=cin, hidden_features=mlp_hidden_dim, out_features=cout, act_layer=act_layer, drop=drop)

        if cin == cout:
            self.res = lambda x: x
        else:
            self.res = nn.Linear(cin, cout)

    def forward(self, x, t, tem_embed=None):
        _, v, c = x.size()
        x = x + self.drop_path(self.spa_attn(self.norm1(x), self.PA*self.mask))

        x = x.view(-1, int(t/self.frame), self.frame, v, c)
        x = x.permute(0, 3, 1, 2, 4).contiguous()
        x = x.view(-1, self.frame, c)
        if tem_embed is not None:
            x += tem_embed
        x = x + self.drop_path(self.tem_attn(self.norm2(x)))

        x = x.view(-1, t, c).transpose(1, 2).contiguous()
        # print('x shape:',x.shape)
        if self.stride > 1:
            diff = abs(x[:, :, 1::self.stride] - x[:, :, 0::self.stride])
            x = torch.cat((self.pool(x), diff), 1)
            x = self.conv(x)
        x = x.view(-1, v, c, t//self.stride)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(-1, v, c)
        x = self.res(x) + self.drop_path(self.mlp(self.norm3(x)))
        return x


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)
    
class TranskeletonModel(nn.Module):
    def __init__(self, num_class=2, num_point=17, num_person=1, in_channels=2, num_frame=15, clip_frame=5,
                drop=0., attn_drop=0., drop_path=0.):
        super().__init__()

        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)
        bn_init(self.data_bn, 1)

        embed_dim = 64
        self.num_frame = num_frame
        self.to_embed = nn.Linear(in_channels, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_point, embed_dim))

        self.tem_embed_1 = nn.Parameter(torch.zeros(1, clip_frame, embed_dim))
        # self.tem_embed_2 = nn.Parameter(torch.zeros(1, clip_frame, embed_dim*2))
        self.tem_embed_3 = nn.Parameter(torch.zeros(1, clip_frame, embed_dim*2))
        
        self.trans1 = trans(64, 64, clip_frame)
        self.trans_max1 = trans(64, 128, clip_frame, stride=3)
        # self.trans2 = trans(128, 128, clip_frame)
        # self.trans_max2 = trans(128, 256, clip_frame, stride=2)
        self.trans3 = trans(128, 256, clip_frame)
        self.trans3_1 = trans(256, 256, clip_frame)

        self.fc = nn.Linear(256, num_class)
        # nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))

    def forward(self, x):
        N, C, T, V, M = x.size()
        # print("1111111111111 xshape",x.shape)
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        # print("2222222222222 xshape",x.shape)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)
        # print("33333333333333 xshape",x.shape)
        x = x.permute(0, 2, 3, 1).contiguous().view(-1, V, C)
        x = self.to_embed(x)
        x += self.pos_embed
        # print("44444444444444 xshape",x.shape)
        x = self.trans1(x, self.num_frame, self.tem_embed_1)
        x = self.trans_max1(x, self.num_frame)
        # x = self.trans2(x, self.num_frame//3, self.tem_embed_2)
        # x = self.trans_max2(x, self.num_frame//5)
        x = self.trans3(x, self.num_frame//3, self.tem_embed_3)
        x = self.trans3_1(x, self.num_frame//3)
        
        c_new = x.size(-1)
        x = x.view(N, M, -1, c_new)
        x = x.mean(2).mean(1)
        # print("before fc x:",x[:5])
        return self.fc(x)
