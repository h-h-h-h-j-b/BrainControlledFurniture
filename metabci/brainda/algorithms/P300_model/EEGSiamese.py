
from ..train.misc import Training
#%%
import torch.nn as nn
import torch
from torch.utils.data import Dataset
import argparse, random, copy
import numpy as np
import itertools
from collections import Counter


class Permute(nn.Module):
    def __init__(self, axes):
        super().__init__()
        self.axes = axes

    def forward(self, x):
        return x.permute(self.axes)

class EEGSiamese(nn.Module):
    """
        Siamese network for image similarity estimation.
        The network is composed of two identical networks, one for each input.
        The output of each network is concatenated and passed to a linear layer. 
        The output of the linear layer passed through a sigmoid function.
        `"FaceNet" <https://arxiv.org/pdf/1503.03832.pdf>`_ is a variant of the Siamese network.
        This implementation varies from FaceNet as we use the `ResNet-18` model from
        `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_ as our feature extractor.
        In addition, we aren't using `TripletLoss` as the MNIST dataset is simple, so `BCELoss` can do the trick.
    """
    def __init__(self, C, T, N, backbone, thresh = 0.5, siamese_type = 'contrastive'):
        super(EEGSiamese, self).__init__()
        # get resnet model

        self.siamese_type = siamese_type
        if siamese_type not in ['contrastive', 'cat']:
            raise ValueError('type wrong')

        self.backbone = backbone
        self.thresh   = thresh

        #(batch, 1, C, T) -> (batch, C, 1, T) -> (batch, 1, C, T) 


        x = torch.rand((1, 1, C, T))
        length = len(self.backbone.extract(x).reshape(-1))


        '''
        siamese
        '''
        if siamese_type == 'contrastive':
            self.projection = nn.Sequential(
                nn.Linear(length, 64),
                nn.ELU(),
                nn.Linear(64, 16)
            )

        elif siamese_type == 'cat':
            self.similar = nn.Sequential(
                nn.Linear(length * 2, 16),
                nn.ELU(),
                nn.Linear(16, 1),
                nn.Sigmoid()
            )


        '''
        classify
        '''
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(length, N),
        )


    def forward_once(self, x):
        x = self.backbone.extract(x)
        x = x.view(x.size()[0], -1) # flatten
        return x
    
    def similarity(self, x1, x2):
        # get two images' features
        result = torch.zeros((x1.shape[0]))

        x1 = self.forward_once(x1)
        x2 = self.forward_once(x2)

        
        if self.siamese_type == 'contrastive':
            x1 = self.projection(x1)
            x2 = self.projection(x2)
            for i in range(result.shape[0]):
                similar = torch.cosine_similarity(x1[i, ...], x2[i, ...], dim=0)
                result[i] = similar
            return result

        elif self.siamese_type == 'cat':
            result = self.similar(torch.cat((x1, x2), 1))
            return result

    

    def forward(self, x):
        # get two images' features
        # print(x.shape)
        x = self.backbone.extract(x)
        x = self.fc(x)

        return x




class Siamese_Training(Training):
    
    def early_stop(self,data_loader:dict):

        self.event_dict = {'Negative': 0, 'Positive': 1}
        for self.epoch in range(self.max_epoch):

            '''
            train
            '''
            train_loss = self.similarity_train(self.model, data_loader['train'])
            '''
            scheduler
            '''
            if self.epoch > self.swa_start:
                self.swa_model.update_parameters(self.model)
                self.swa_scheduler.step()
                # Update bn statistics for the swa_model at the end
                '''
                update bn every time when the swa model' weihts update, maybe this way is good
                '''
                self.update_bn(data_loader['train'], self.swa_model, device = self.device)
                self.got_model = self.swa_model
                
            else:
                if self.epoch < self.warmup_dur:
                    if self.warmup_val:
                        for opt in self.optimizer:
                            opt.param_groups[0]['lr'] = self.warmup_val
                            
                        if self.epoch == self.warmup_dur - 1:

                            for i, opt in enumerate(self.optimizer):
                                opt.param_groups[0]['lr'] = opt.param_groups[0]['initial_lr']                      
                else:
                    for sch in self.scheduler:
                        sch.step()
                self.got_model = self.model


            '''
            valid
            '''
            self.valid_loss, valid_y, valid_pred_y  = self.similarity_evaluate(self.got_model, data_loader['valid'])
            '''
            compute performance
            '''
            self.valid_recall = self.compute_recall(self.event_dict, valid_y, valid_pred_y)
            self.valid_acc    = (valid_y == valid_pred_y).sum()/ len(valid_y)
            '''
            patience
            '''
            if self.reach_patience(self.early_type):
                break
            '''
            save
            '''
            if self.save_path != None:
                self.pth_save(self.save_path)
            '''
            dynamic plot
            '''
            title = 'loss'
            self.vis.line(
                     X = np.column_stack((
                             self.epoch,
                             self.epoch,
                        )),
                     Y = np.column_stack((
                             train_loss,
                             self.valid_loss,
                         )),
                     opts = { 
                            'title'   :  title,
                            'legend'  :  ['train', 'valid'],
                             'dash': np.array(['solid', 'solid']),
                             },
                     win = title,
                     update='append',
                 )


            title = 'marcro recall'
            self.vis.line(
                     X = np.column_stack((
                             self.epoch,
                        )),
                     Y = np.column_stack((
                             np.array(self.valid_recall).mean(),
                             
                         )),
                     
                     opts = { 
                            'title'   :  title,
                            'legend'  :  ['valid'],
                             },
                     
                     win = title,
                     update='append',
                 )

            title = 'valid recall'
            self.vis.line(
                    X = np.array([self.epoch] * len(self.event_dict.keys() ) ).T [None, :]  , 
                    Y = np.array(self.valid_recall).T [None, :],  
                    opts = { 
                            'title'   :  title,
                            'legend'  :  [key for key in self.event_dict.keys()],
                            },
                    win = title,
                    update='append',
                )
        

    def similarity_train(self, model, dataloader):
        model.train() # model的训练模式，保证batchnorm和dropout的参数是进行训练计算的
        loss_sum = 0; num_batches = 0        
        y_true = [];  y_pred = []
        for batch_idx, (X1, X2, y) in enumerate(dataloader):
            X1 = X1.to(self.device); X2 = X2.to(self.device)
            y = y.to(self.device)

            outputs = model.similarity(X1, X2).squeeze()
            _loss = self.train_loss_fn(outputs, y)
            
            for opt in self.optimizer:
                opt.zero_grad()
            _loss.backward() # flooding
            if self.gradient_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip)
            for opt in self.optimizer:
                opt.step()
            if hasattr(model, 'max_norm'):
                model.max_norm()

            loss_sum += _loss.item()
            num_batches += 1

        return loss_sum/num_batches

    

    def similarity_evaluate(self, model, dataloader):
        model.eval()
        loss_sum = 0; num_batches = 0            
        y_pred = [];  y_true = []        
        with torch.no_grad():
            for batch_idx, (X1, X2, y) in enumerate(dataloader):
                X1 = X1.to(self.device); X2 = X2.to(self.device)
                y = y.to(self.device)

                outputs = model.similarity(X1, X2).squeeze()
                _loss = self.valid_loss_fn(outputs, y)

                pred = torch.where(outputs > model.thresh, 1, 0)



                y_true.append(y.cpu().numpy())
                y_pred.append(pred.cpu().numpy())


                loss_sum += _loss.item()
                num_batches += 1
        
        y_true = np.array(list(itertools.chain.from_iterable(y_true))) #把list展平
        y_pred = np.array(list(itertools.chain.from_iterable(y_pred))) #把list展平


        print('Valid True: {};  Pred: {}'.format(Counter(y_true), Counter(y_pred)))
        
        return loss_sum/num_batches, y_true, y_pred























class APP_MATCHER(Dataset):
    def __init__(self, data_x, data_y, class_num):
        super(APP_MATCHER, self).__init__()
        # get MNIST dataset
        self.class_num = class_num        

        self.data_x = torch.tensor(data_x, dtype = torch.float32) # (n_samples, 1, C, T)
        self.data_y = torch.tensor(data_y, dtype = torch.long) # (n_samples)

        # as `self.dataset.data`'s shape is (Nx28x28), where N is the number of
        # examples in MNIST dataset, a single example has the dimensions of
        # (28x28) for (WxH), where W and H are the width and the height of the image. 
        # However, every example should have (CxWxH) dimensions where C is the number 
        # of channels to be passed to the network. As MNIST contains gray-scale images, 
        # we add an additional dimension to corresponds to the number of channels.
        self.group_examples()

    def group_examples(self):
        """
            To ease the accessibility of data based on the class, we will use `group_examples` to group 
            examples based on class. 
            Every key in `grouped_examples` corresponds to a class in MNIST dataset. For every key in 
            `grouped_examples`, every value will conform to all of the indices for the MNIST 
            dataset examples that correspond to that key.
        """

        # get the targets from MNIST dataset
        np_arr = np.array(self.data_y.clone())
        # group examples based on class
        self.grouped_examples = {}
        for i in range(0,self.class_num):
            self.grouped_examples[i] = np.where((np_arr==i))[0]
    
    def __len__(self):
        return self.data_x.shape[0]
    
    def __getitem__(self, index):
        """
            For every example, we will select two images. There are two cases, 
            positive and negative examples. For positive examples, we will have two 
            images from the same class. For negative examples, we will have two images 
            from different classes.
            Given an index, if the index is even, we will pick the second image from the same class, 
            but it won't be the same image we chose for the first class. This is used to ensure the positive
            example isn't trivial as the network would easily distinguish the similarity between same images. However,
            if the network were given two different images from the same class, the network will need to learn 
            the similarity between two different images representing the same class. If the index is odd, we will 
            pick the second image from a different class than the first image.
        """

        # pick some random class for the first image
        selected_class = random.randint(0, self.class_num-1)
        # pick a random index for the first image in the grouped indices based of the label
        # of the class
        random_index_1 = random.randint(0, self.grouped_examples[selected_class].shape[0]-1)
        # pick the index to get the first image
        index_1 = self.grouped_examples[selected_class][random_index_1]
        # get the first image
        image_1 = self.data_x[index_1].clone().float()
        # same class
        if index % 2 == 0:
            # pick a random index for the second image
            random_index_2 = random.randint(0, self.grouped_examples[selected_class].shape[0]-1)
            # ensure that the index of the second image isn't the same as the first image
            while random_index_2 == random_index_1:
                random_index_2 = random.randint(0, self.grouped_examples[selected_class].shape[0]-1)
            # pick the index to get the second image
            index_2 = self.grouped_examples[selected_class][random_index_2]
            # get the second image
            image_2 = self.data_x[index_2].clone().float()
            # set the label for this example to be positive (1)
            target = torch.tensor(1, dtype=torch.float)
        # different class
        else:
            # pick a random class
            other_selected_class = random.randint(0, self.class_num-1)
            # ensure that the class of the second image isn't the same as the first image
            while other_selected_class == selected_class:
                other_selected_class = random.randint(0, self.class_num-1)

            # pick a random index for the second image in the grouped indices based of the label
            # of the class
            random_index_2 = random.randint(0, self.grouped_examples[other_selected_class].shape[0]-1)
            # pick the index to get the second image
            index_2 = self.grouped_examples[other_selected_class][random_index_2]
            # get the second image
            image_2 = self.data_x[index_2].clone().float()
            # set the label for this example to be negative (0)
            target = torch.tensor(0, dtype=torch.float)

        return image_1, image_2, target



#%%

if __name__ == '__main__':
    import torch
    import torch.nn as nn
    # NLP Example
    batch, sentence_length, embedding_dim = 20, 5, 10
    embedding = torch.randn(batch, sentence_length, embedding_dim)
    layer_norm = nn.LayerNorm(embedding_dim)
    # Activate module
    layer_norm(embedding)
    # Image Example
    N, C, H, W = 20, 5, 10, 10
    input = torch.randn(N, C, H, W)
    # Normalize over the last three dimensions (i.e. the channel and spatial dimensions)
    # as shown in the image below
    layer_norm = nn.LayerNorm([C, H, W])
    output = layer_norm(input)













