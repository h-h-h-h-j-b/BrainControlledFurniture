
#%%
import torch
from torch import nn, Tensor
from typing import Any, Callable, List, Optional
from torchvision.ops import Conv2dNormActivation
from typing import Callable, List, Optional, Sequence, Tuple, Union



def _make_divisible(v: float, divisor: int, min_value: Optional[int] = None) -> int:
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    It can be seen here:
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v







# necessary for backwards compatibility
class InvertedResidual(nn.Module):
    def __init__(
        self, inp: int, oup: int, kernel_size:Tuple[int, int], stride: int, expand_ratio: int, norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super().__init__()
        self.stride = stride
        if stride not in [1, 2]:
            raise ValueError(f"stride should be 1 or 2 instead of {stride}")

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers: List[nn.Module] = []
        if expand_ratio != 1:
            # pw
            layers.append(
                Conv2dNormActivation(inp, hidden_dim, kernel_size=1, norm_layer=norm_layer, activation_layer=nn.ELU)
            )
        layers.extend(
            [
                # dw
                Conv2dNormActivation(
                    hidden_dim,
                    hidden_dim,
                    kernel_size,
                    stride=stride,
                    groups=hidden_dim,
                    norm_layer=norm_layer,
                    activation_layer=nn.ELU,
                ),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                norm_layer(oup),
            ]
        )
        self.conv = nn.Sequential(*layers)
        self.out_channels = oup
        self._is_cn = stride > 1

    def forward(self, x: Tensor) -> Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)





def constraint(max_val, param, eps = 1e-8):            
    norm = param.norm(2, dim=0, keepdim=True)
    desired = torch.clamp(norm, 0, max_val)
    param = param * (desired / (eps + norm))



class EEGMobileNetV2(nn.Module):
    def __init__(
        self,
        C:int = 59, T:int = 250,
        F1:int = 32,
        unit:Tuple[int, int] = (1, 9), # kernel , 3x3 = 9
        t:int = 6, # expand ratio
        n: list = [1, 2, 2, 3],
        width_mult: float = 1.0, round_nearest: int = 8,
        drop: float = 0.2,
        num_classes = 3,
        max_norm_ratio:float = 1,
    ) -> None:
        super().__init__()
        

        block = InvertedResidual
        norm_layer = nn.BatchNorm2d 


        # only check the first element, assuming user knows t,c,n,s are required

        # building first layer
        F1 = _make_divisible(F1 * width_mult, round_nearest)
        F2 = _make_divisible( 8 *F1 * max(1.0, width_mult), round_nearest)
        

        self.features = nn.Sequential(
            # Time-Spatial
            Conv2dNormActivation(1,  F1, kernel_size = (1, 49), stride= (1, 2), norm_layer=norm_layer, activation_layer= None),
            Conv2dNormActivation(F1,  F1, kernel_size = (C, 1), stride= 1, norm_layer=norm_layer, activation_layer= nn.ELU, padding=0),

            InvertedResidual(F1, F1//2 , unit, stride = 1, expand_ratio = 1, norm_layer=norm_layer),

            InvertedResidual  (F1//2, int(1.5 * F1//2) , unit, stride = 2, expand_ratio = t, norm_layer=norm_layer),
            *[InvertedResidual(int(1.5 * F1//2), int(1.5 * F1//2) , unit, stride = 1, expand_ratio = t, norm_layer=norm_layer) for i in range(n[0])],
            nn.Dropout(p=drop),

            InvertedResidual  (int(1.5 * F1//2), F1 , unit, stride = 2, expand_ratio = t, norm_layer=norm_layer),
            *[InvertedResidual(F1, F1 , unit, stride = 1, expand_ratio = t, norm_layer=norm_layer) for i in range(n[1])],
            nn.Dropout(p=drop),

            InvertedResidual  (F1, 2*F1 ,   unit, stride = 2, expand_ratio = t, norm_layer=norm_layer),
            *[InvertedResidual(2*F1, 2*F1 , unit, stride = 1, expand_ratio = t, norm_layer=norm_layer) for i in range(n[2])],
            nn.Dropout(p=drop),

            InvertedResidual  (2*F1, 4*F1 ,   unit, stride = 2, expand_ratio = t, norm_layer=norm_layer),
            *[InvertedResidual(4*F1, 4*F1 ,   unit, stride = 1, expand_ratio = t, norm_layer=norm_layer) for i in range(n[3])],
            nn.Dropout(p=drop),


            Conv2dNormActivation(4*F1,  F2, unit, stride= 2, norm_layer=norm_layer, activation_layer= nn.ELU),
            nn.Dropout(p=drop),

            nn.AdaptiveAvgPool2d( (1, 1) ),
        ) 

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(F2, num_classes),
        )

        self.max_norm_ratio = max_norm_ratio

        # weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    
    def extract(self, x:Tensor)->Tensor:
        self.max_norm()
        x = self.features(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        x = self.extract(x)
        x = self.fc(x)
        return x


    def max_norm(self):
        eps = 1e-8
        for name, param in self.named_parameters():
            # print(name)
            if 'bias' not in name:    # bias项不进行最大范数约束，只约束weight项
                if 'conv' in name:                
                    constraint(2 * self.max_norm_ratio, param)
                    # print(name)
                if 'fc' in name:
                    constraint(0.5 * self.max_norm_ratio, param)
                    # print(name)

def model_params_num(model):
    num_params = sum(p.numel() for p in model.parameters())                              # Total parameters
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Trainable parameters
    return num_params, num_trainable_params


if __name__ == '__main__':


    # from torchview import draw_graph
    # import graphviz
    # import matplotlib.pyplot as plt
    # graphviz.set_jupyter_format('png')

    # model = MobileNetV2(num_classes = 3,
    #                     width_mult = 1.0,
    #                     dropout = 0.25,
    #                     )
    # batch_size = 1
    # # device='meta' -> no memory is consumed for visualization
    # model_graph = draw_graph(model, input_size=(batch_size, 3, 256, 256), device='meta', 
    #                          expand_nested = True, 
    #                         # roll=True
    #                         # graph_dir = 'LR'
    #                          )
    # model_graph.visual_graph
    

    # from torch.utils.tensorboard import SummaryWriter

    # writer = SummaryWriter("eeg/")
    model = EEGMobileNetV2(
                        C = 59, T = 250,
                        F1 = 12,
                        unit = (1, 9), # kernel , 3x3 = 9
                        t = 3, # expand ratio
                        n = [1, 2, 2, 3],
                        width_mult = 1, round_nearest = 8,
                        drop = 0.2,
                        num_classes = 3,
                        )
    X = torch.rand(1, 1, 59, 250)

    out = model(X)
    print(out.shape)

    # writer.add_graph(model, X)
    # writer.close()

    print( model_params_num(model)  )
