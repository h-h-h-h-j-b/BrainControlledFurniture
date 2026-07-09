
#%%
import torch.nn.functional as F
import matplotlib.pyplot as plt
from thop import profile
from torch import nn
from torch import Tensor
from einops.layers.torch import Rearrange, Reduce
import matplotlib.pyplot as plt
import torch
import math
from einops import rearrange, reduce, repeat


class ConvBlock(nn.Module):
    def __init__(self,in_chs , out_chs, kernel_size):
        super(ConvBlock,self).__init__()
        self.conv = nn.Conv2d(in_chs, out_chs, kernel_size, bias=False)
        self.bn   = nn.BatchNorm2d(out_chs)
        self.elu  = nn.ELU()
    
    def forward(self,x):
        
        x = self.conv(x)
        x = self.bn(x)
        x = self.elu(x)
        
        return x


class PoolingBlock(nn.Module):
    def __init__(self, kernel_size = (1, 2), dropout = 0.5, pool_type = 'maxpool'):
        super(PoolingBlock,self).__init__()
        if pool_type not in ['maxpool', 'avgpool']:
            raise ValueError('pool type error')
        if pool_type == 'maxpool':        
            self.pool = nn.MaxPool2d(kernel_size)
        elif pool_type == 'avgpool':
            self.pool = nn.AvgPool2d(kernel_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self,x):
        x = self.pool(x)
        x = self.dropout(x)
        
        return x




class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)  
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class GELU(nn.Module):
    def forward(self, input: Tensor) -> Tensor:
        return input*0.5*(1.0+torch.erf(input/math.sqrt(2.0)))





class PatchEmbedding(nn.Module):
    def __init__(self, C, emb_size):
        super(PatchEmbedding,self).__init__()

        self.deepcovnet = nn.Sequential(
            nn.Conv2d(1, emb_size, (1,15) ),
            ConvBlock(emb_size, emb_size, (C,1)),
            PoolingBlock((1,2), 0.5, 'avgpool')
        )

        self.projection = nn.Sequential(
            Rearrange('b e (h) (w) -> b (h w) e'),
        )


    def forward(self, x: Tensor) -> Tensor:
        b, _, _, _ = x.shape
        x = self.deepcovnet(x) # (batch, vrtural_channel, 1, timepoints)
        x = self.projection(x) # (batch, timepoints, vrtural_channel)

        return x



class TransformerEncoderBlock(nn.Sequential):
    def __init__(self,
                 emb_size,
                 num_heads,
                 drop_p,
                 forward_expansion,
                 ):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(
                    emb_size, expansion=forward_expansion, drop_p=drop_p),
                nn.Dropout(drop_p)
            )
            ))




class EEGConformer(nn.Sequential):
    def __init__(self, C = 59, emb_size = 25, 
                 num_heads = 5, drop_p = 0.5, 
                 forward_expansion = 4,  depth = 2,
                 
                 ):

        super(EEGConformer,self).__init__()
        self.patch_emb =  PatchEmbedding(C, emb_size)
        self.transformer = nn.Sequential(
            *[TransformerEncoderBlock(
                                        emb_size, 
                                        num_heads, 
                                        drop_p,
                                        forward_expansion,
                                        
                                        ) for _ in range(depth)]
        )

        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(118*25, 256),
            nn.ELU(),       
        )
        self.fc = nn.Linear(256, 2)


    def extract(self, x):
        x = self.patch_emb(x)   # (batch, timepoints, vrtural_channel)
        x = self.transformer(x) # (batch, timepoints, vrtural_channel)
        x = self.project(x)
        return x

    def forward(self, x):
        x = self.extract(x)
        x = self.fc(x)
        return x



def model_params_num(model):
    num_params = sum(p.numel() for p in model.parameters())                              # Total parameters
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Trainable parameters
    return num_params, num_trainable_params


if __name__ == '__main__':
        
    C = 32; T = 250
    model = EEGConformer(
                        C = 32, emb_size = 25,
                        num_heads = 5, drop_p = 0.5, 
                        forward_expansion = 4,  depth = 2,
                      )
    # print(model)
    x = torch.rand(1, 1, C, T)
    # pred = model(x)
    #
    # print(model_params_num(model))
    flops, params = profile(model, inputs=(x,))
    print(f"FLOPs: {flops / 1e9} G, Params: {params / 1e6} M")