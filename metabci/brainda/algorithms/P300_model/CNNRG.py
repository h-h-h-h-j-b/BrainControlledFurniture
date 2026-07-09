#%%
import torch.nn as nn
import torch
import torch.nn.functional as F

class CNNRG(nn.Module): #注意该模型没有加入maxnorm，以后再加入

    def __init__(self, C, T, N):
        super(CNNRG,self).__init__()
        self.block1 = nn.Sequential(
                nn.BatchNorm1d(C),
                nn.Conv1d(C, 16, 1),
        )
        
        self.block2 = nn.Sequential(
                nn.Conv2d(16, 16,  (1, 18), stride=18), # 论文中进行了 6 降采样，因此升上去，本质就是BN3
                nn.BatchNorm2d(16),
                nn.ReLU()
        )
        
        self.fc = nn.Sequential(
                    nn.Flatten(),
                    nn.Dropout(0.5),
                    nn.Linear(16*13,144),
                    nn.Linear(144, N),

        )
        self.init_glorot_uniform()

    def init_glorot_uniform(self):
        '''
        Glorot 均匀分布初始化器，也称为 Xavier 均匀分布初始化器。
        https://keras.io/zh/initializers/
        '''
        for name, p in self.named_parameters():
            if  name in ['block1.1', 'block2.0']:
                nn.init.xavier_uniform_(p.data, gain=nn.init.calculate_gain('relu'))

            

    def forward(self, x):
        '''
        input x.shape: (batch, 1, C, T)
        '''
        x = x[:, 0, :, :] # (batch, C, T)
        # print(x.shape)
        x = self.block1(x)[:, :, None, :] # (B, C, 1, T)
        x = self.block2(x)
        # print(x.shape)
        x = self.fc(x)
        return x


if __name__ == '__main__':
    batch = 32
    C = 63
    T = 250
    x = torch.rand(batch,1, C, T)
    model = CNNRG(C, T, 3)
    out = model(x)
    # print(out.shape)

    # batch = 32
    # C = 62
    # T = 250
    # input_shape = ( batch, T, C)
    # x = tf.random.normal(input_shape)
    # model = CNN1(C, T)
    # out = model(x)
    # # print(out.shape)
