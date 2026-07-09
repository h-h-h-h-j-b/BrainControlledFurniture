# -*- coding: utf-8 -*-
"""
Created on Fri May 20 19:45:30 2022

@author: home
"""
#%%

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile

# from fightingcv_attention.attention.SEAttention import SEAttention


import math

class PositionalEncoding(nn.Module):
    
    def __init__(self, in_features, out_features, num_scales = 3, dropout=0.1):
        super(PositionalEncoding, self).__init__()


        self.num_scales = num_scales
        self.dropout = nn.Dropout(p=dropout)
        
        self.fc = nn.Linear(in_features=in_features, out_features=out_features)
        self.act_fn = nn.PReLU()
        
        self.max_len = 5000
        
        print('[INFO] Maximum length of pos_enc: {}'.format(self.max_len))

        pe = torch.zeros(self.max_len, out_features)
        position = torch.arange(0, self.max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, out_features, 2).float() * (-math.log(10000.0) / out_features))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = self.act_fn(self.fc(x))

        if self.num_scales > 1:
            hop = self.max_len // x.size(0)
            pe = self.pe[hop//2::hop, :]
        else:
            pe = self.pe

        if pe.shape[0] != x.size(0):
            pe = pe[:x.size(0), :]

        x = x + pe
        x = self.dropout(x)

        return x


class Transformer(nn.Module):

    def __init__(self, in_features, d_model, nheads, num_encoder_layers,  feedforward_dim, pool='attn', N =2, num_scales = 3):

        super(Transformer, self).__init__()
        
        self.model_dim = d_model
        self.feedforward_dim = feedforward_dim
        
        self.in_features = in_features

        self.pos_encoding = PositionalEncoding(self.in_features, self.model_dim, num_scales)
        
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=self.model_dim,
            nhead=nheads,
            dim_feedforward=self.feedforward_dim,
            dropout=0.1,
            # norm_first= True
        )
        self.transformer = nn.TransformerEncoder(self.transformer_layer, num_layers=num_encoder_layers)
                                                

        self.pool = pool

        if pool == 'attn':
            self.w_ha = nn.Linear(self.model_dim, self.model_dim, bias=True)
            self.w_at = nn.Linear(self.model_dim, 1, bias=False)
        
        self.fc = nn.Linear(self.model_dim, N)

    def forward(self, x):
        x = x.transpose(0, 1)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        x = x.transpose(0, 1)

        if self.pool == 'mean':
            x = x.mean(dim=1)

        elif self.pool == 'attn':
            a_states = torch.tanh(self.w_ha(x))
            alpha = torch.softmax(self.w_at(a_states), dim=1).view(x.size(0), 1, x.size(1))
            x = torch.bmm(alpha, a_states).view(x.size(0), -1)
        elif self.pool == None:
            x = x
        
        out = self.fc(x)
        # print('out:',out.shape)  #torch.Size([6, 2])
        
        return out











def model_params_num(model):
    num_params = sum(p.numel() for p in model.parameters())                              # Total parameters
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Trainable parameters
    
    return num_params, num_trainable_params

class ConvBlock(nn.Module):
    def __init__(self,in_chs , out_chs, kernel_size, act , padding):
        super(ConvBlock,self).__init__()
        
        self.conv = nn.Conv2d(in_chs, out_chs, kernel_size, bias=False, padding=padding)
        self.bn   = nn.BatchNorm2d(out_chs)

        if act == 'elu':
            self.elu  = nn.ELU()
        elif act =='prelu':
            self.elu  = nn.PReLU()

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
    

def constraint(max_val, param, eps = 1e-8):            
    norm = param.norm(2, dim=0, keepdim=True)
    desired = torch.clamp(norm, 0, max_val)
    param = param * (desired / (eps + norm))


class DeepConvNet(nn.Module):
    
    def __init__(self, C, T, size, dropout, N, pool_type = 'maxpool', max_norm_ratio = 1, 
                 hyper_sphere = False, channel_rate = 1, act = 'elu', padding = 0,
                 ):
        super(DeepConvNet,self).__init__()
        

        base_pyramid_channel = np.array( [25, 50, 100, 200] )
        pyramid_channel = np.array( base_pyramid_channel * channel_rate, dtype = np.int32)
        print('pyramid_channel: {}'.format(pyramid_channel))


        self.conv = nn.Conv2d(1, pyramid_channel[0], (1,size), padding = padding )   # -4        # (time filters)

        self.block = nn.Sequential(

                ConvBlock(pyramid_channel[0], pyramid_channel[0], (C,1), act, 0),       # (spatial filters)
                PoolingBlock((1,2), dropout, pool_type),   # //2
                
                ConvBlock(pyramid_channel[0], pyramid_channel[1], (1,size), act, padding),     # -4
                PoolingBlock((1,2), dropout, pool_type), # //2
                
                ConvBlock(pyramid_channel[1], pyramid_channel[2], (1,size), act, padding),    # -4
                PoolingBlock((1,2), dropout, pool_type), # //2

                ConvBlock(pyramid_channel[2], pyramid_channel[3], (1,size), act, padding),   # -4
                PoolingBlock((1,2), dropout, pool_type), # //2
            )
        
        a = (size-1)
        self.len_ = ((((T-a)//2 - a )//2 - a)//2-a)//2
        # print(self.len_)

        self.max_norm_ratio = max_norm_ratio
        

        if  padding == 0:
            self.fc = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(self.len_ *  pyramid_channel[3], N),
                )

        self.hyper_sphere = hyper_sphere


    def fpn(self, x):
                
        x = self.conv(x)
        x = self.block[0](x)
        x = self.block[1](x)  # (B, C, L)

        x = self.block[2](x)
        x = self.block[3](x)
        p1 = x.squeeze(2) # (B, C, L) (6, 50, 52)
        # print(p1.shape)

        x = self.block[4](x)
        x = self.block[5](x)
        p2 = x.squeeze(2) # (B, C, L) (6, 100, 19)
        # print(p2.shape)

        x = self.block[6](x)
        p3 = x.squeeze(2) # (B, C, L) (6, 200, 5)
        # print(p3.shape)

        
        return [p1, p2, p3]
    

    def extract(self, x):
        self.max_norm()
        x = self.conv(x)
        x = self.block(x)

        if self.hyper_sphere:
            '''
            project features to hyper sphere, 
            this will make thoese features more easy to classified
            by linear classifer. In this way i could also use linear
            svm to classify and svm ensembles.
            '''
            x = F.normalize(x, p=2, dim=1) # 2 is hyper sphere
        
        return x

    def forward(self, x):
        x = self.extract(x)
        x = self.fc(x)
        # print('x:',x.shape) #torch.Size([6, 2])
        
        return x
    
    def max_norm(self):
        eps = 1e-8
        for name, param in self.named_parameters():
            if 'bias' not in name:    # bias项不进行最大范数约束，只约束weight项
                
                if (   name == 'conv.weight' or 
                       name == 'block.0.conv.weight' or 
                       name == 'block.2.conv.weight' or 
                       name == 'block.4.conv.weight' or 
                       name == 'block.6.conv.weight'):
                    constraint(2 * self.max_norm_ratio, param)
                    
                    # print(name)
                    
                elif name == 'fc.1.weight':
                    constraint(0.5 * self.max_norm_ratio, param)
                    # print(name)


class DCN_FPN_TFM(nn.Module):
    def __init__(self, conv_dim, backbone, tfm, freeze_backbone = False):
        super(DCN_FPN_TFM, self).__init__()
        '''
        启发于：
        https://github.com/gist-ailab/SleePyCo
        '''
        self.freeze_backbone = freeze_backbone
        self.backbone =  backbone.eval() if self.freeze_backbone else backbone
        self.conv = nn.ModuleList([          # 在 pytoch model class 中，使用  module list 才会被 pytorch 梯度 记录，保存，不要用  python list
                                   nn.Conv1d(50,   conv_dim, 1),
                                   nn.Conv1d(100,  conv_dim, 1), 
                                   nn.Conv1d(200,  conv_dim, 1),
                                   ])
        
        self.tfm = tfm

    def forward(self, x):
        if self.freeze_backbone:
            self.backbone.eval()
            with torch.no_grad():
                p_list = self.backbone.fpn(x) # [p1,p2,p3]
        else:
            p_list = self.backbone.fpn(x)
            # p_list = self.backbone(x)
        outputs = []
        for i, p in  enumerate(p_list):
            # token = self.conv[i](p).transpose(1, 2)  #(B, C, L) --> (B, L, C)
            # #token: torch.Size([6, 52, 96])
            # outputs.append(self.tfm(token))  # (B, N)#self.tfm: torch.Size([6, 2])

            # print(f"Layer {i}, Input shape: {p.shape}")
            conv_out = self.conv[i](p)
            # print(f"Conv output shape: {conv_out.shape}")
            if conv_out.dim() == 2:
                conv_out = conv_out.unsqueeze(-1)  # 如果被压成二维，加一个长度维度
            token = conv_out.transpose(1, 2)  # (B, C, L) -> (B, L, C)
            outputs.append(self.tfm(token))

        # output = torch.cat(outputs, dim=1) #output: torch.Size([6, 6])
        output = torch.stack(outputs, dim=1).mean(dim=1)
        return output

if __name__ =='__main__':
    C = 32
    T = int( np.ceil( 250) )

    x = torch.rand(1, 1, 32, 250)
    backbone = DeepConvNet(32, 250, 15, 0.5, 2,'maxpool')


    in_features  = 96; d_model = 96;  nheads = 6;
    num_encoder_layers = 8; feedforward_dim = 128;
    pool = 'attn'
    tfm = Transformer(in_features,  d_model,
                nheads, num_encoder_layers,
                feedforward_dim,
                 pool=pool
                )

    model = DCN_FPN_TFM(in_features, backbone, tfm)
    # model(x)
    flops, params = profile(model, inputs=(x,))
    print(f"FLOPs: {flops / 1e9} G, Params: {params / 1e6} M")



    # print(model.extract(x).shape)
    # print( model_params_num(model))



# if __name__ == '__main__':
#     classifier = Transformer(nheads=8, num_encoder_layers=6, 
#                              in_features = 128, d_model = 128, nheads, 
#                              num_encoder_layers,  
#                              feedforward_dim

#                              pool='attn')





