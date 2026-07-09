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


def model_params_num(model):
    num_params = sum(p.numel() for p in model.parameters())                              # Total parameters
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Trainable parameters
    
    return num_params, num_trainable_params



class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, max_norm=1, **kwargs):
        self.max_norm = max_norm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        self.weight.data = torch.renorm(
            self.weight.data, p=2, dim=0, maxnorm=self.max_norm
        )
        return super(Conv2dWithConstraint, self).forward(x)


class Conv2D(nn.Module):
    def __init__(self,in_chs , out_chs, ks, drop, padding = 0):
        super(Conv2D,self).__init__()
        
        self.block = nn.Sequential(
                nn.Conv2d(in_chs, out_chs, ks, bias=False, padding = padding),
                nn.BatchNorm2d(out_chs),
                nn.ELU(),
                nn.Dropout(drop),
        )

    def forward(self,x):
        
        return self.block(x)



class DepthWiseConv2D(nn.Module):
    def __init__(self,in_chs , out_chs, ks, drop, padding = 0, max_norm = np.inf):
        super(DepthWiseConv2D,self).__init__()

        self.block = nn.Sequential(
                Conv2dWithConstraint(in_chs, out_chs, ks, groups = in_chs, bias = False, padding = padding, max_norm=max_norm),
                nn.BatchNorm2d(out_chs),
                nn.ELU(),
                nn.Dropout(drop),
        )

    def forward(self,x):
        
        return self.block(x)










class EEGInception(nn.Module): #注意该模型没有加入maxnorm，以后再加入
    
    def __init__(self, C = 32, T = 1, sfreq = 250, F1 = 8, D = 2, time_win = [0.5, 0.25, 0.125],
                 drop = 0.25, pool_size = 4, n_class = 2,
                 ):
        super(EEGInception,self).__init__()
        
        k_list = []
        for win in time_win:
            k = int(win * sfreq)
            k_list.append(k)
        
        '''Stage 1 '''
        self.Aincep1 = nn.Sequential(
                    Conv2D(1, F1, (1, k_list[0]),  drop, padding = 'same'),
                    DepthWiseConv2D(F1, D*F1, (C, 1), drop, max_norm = 1 ))
       
        self.Aincep2 = nn.Sequential(
                    Conv2D(1, F1, (1, k_list[1]),  drop, padding = 'same'),
                    DepthWiseConv2D(F1, D*F1, (C, 1), drop, max_norm = 1 ))

        self.Aincep3 = nn.Sequential(
                    Conv2D(1, F1, (1, k_list[2]),  drop, padding = 'same'),
                    DepthWiseConv2D(F1, D*F1, (C, 1), drop, max_norm = 1 ))
        
        self.Aavgpool = nn.AvgPool2d( (1, pool_size) )

    
        '''Stage 2 '''
        self.Bincep1 = Conv2D(3*D*F1, F1, (1, k_list[0]//pool_size),  drop, padding = 'same')
        self.Bincep2 = Conv2D(3*D*F1, F1, (1, k_list[1]//pool_size),  drop, padding = 'same')
        self.Bincep3 = Conv2D(3*D*F1, F1, (1, k_list[2]//pool_size),  drop, padding = 'same')
        self.Bavgpool = nn.AvgPool2d( (1, 2) )

        '''Stage 3 '''
        self.block = nn.Sequential(
                    Conv2D(3*F1, 3*F1//2, (1, k_list[1]//pool_size), drop, padding  = 'same'),
                    nn.AvgPool2d( (1, 2) ),

                    Conv2D(3*F1//2, 3*F1//4, (1, k_list[1]//pool_size//2), drop, padding  = 'same'),
                    nn.AvgPool2d( (1, 2) ),
        )   


        '''
        FC layer
        '''

        x = torch.rand( 1, 1, C, int(T*sfreq) )
        x = self.Aavgpool(torch.cat([ self.Aincep1(x), 
                                      self.Aincep2(x),
                                      self.Aincep3(x)] , dim = 1 ))
        
        x = self.Bavgpool(torch.cat([ self.Bincep1(x), 
                                      self.Bincep2(x),
                                      self.Bincep3(x)] , dim = 1 ))
        x = self.block(x)
        featrue_dim = len(x.reshape(-1))

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(featrue_dim, n_class),
        )


        print('incpetion(s):{}, featrue dim: {}'.format([k_list[0]/sfreq, k_list[1]/sfreq, k_list[2]/sfreq,], featrue_dim))
    def extract(self, x):
        ''' 
        x.shape
        [batch, 1, C, T]
        '''

        x = self.Aavgpool(torch.cat([ self.Aincep1(x), 
                                      self.Aincep2(x),
                                      self.Aincep3(x)] , dim = 1 ))
        
        x = self.Bavgpool(torch.cat([ self.Bincep1(x), 
                                      self.Bincep2(x),
                                      self.Bincep3(x)] , dim = 1 ))
        x = self.block(x)

        return x

    def forward(self, x):
        x = self.extract(x)
        x = self.fc(x)
        return x





if __name__ =='__main__':
    C = 32 # electrods
    T = 1  # second
    sfreq = 250
    
    x = torch.rand(1,1, C, int(T*sfreq) )

    model = EEGInception( C,  T, sfreq)

    # out = model(x)
    #
    # print(model_params_num(model))

    flops, params = profile(model, inputs=(x,))
    print(f"FLOPs: {flops / 1e9} G, Params: {params / 1e6} M")
        
