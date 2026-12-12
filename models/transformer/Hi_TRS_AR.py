import sys
sys.path.append('./')

from .Hi_TRS import Hi_TRS
import torch



class Hi_TRS_AR(Hi_TRS):

    # d_model, dim_feedforward, nhead, d_att, dp_rate, layer_num
    def __init__(self, w_size, d_model, nhead, d_att, dp_rate, layer_num, label_num,j_num,j_dim,return_feature=False):
        super().__init__(w_size, d_model, nhead, d_att, dp_rate, layer_num,j_num,j_dim)

        # self.c_cls = torch.nn.Linear(self.c_d_model, label_num)
        self.return_feature = return_feature
        if not return_feature:self.v_cls = torch.nn.Linear(d_model * 4, 2)
        self.cls_leval = ''
        
        self.init_params()
        
    def init_params(self):
        for layer in self.children():
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
            else:
                for ll in layer.children():
                    if hasattr(layer, 'reset_parameters'):
                        layer.reset_parameters()
                        
    def forward(self, x):
        #c_forward = self.c_forward_no_token
        #v_forward = self.v_forward_no_token
        x,w_pad_mask = x['joint_seq'],x['w_pad_mask']
        # if self.cls_leval == 'clip':
        #     # print("clip forward")
        #     score = self.clip_cls_forward(x)
        #     return score
        # print("not clip forward")
        # print("input w_pad_mask shape:",w_pad_mask.shape)
        # print("x shape:{}".format(x.shape))
        # x = x.unsqueeze(3)
        c_forward = self.c_forward
        v_forward = self.v_forward
        # input shape:
        #x: [batch_size, window_num, self.w_size, 2, self.joint_num, self.j_dim]

        batch_size, w_num, w_size, body_num, j_num, j_dim = x.shape
        # print(x.shape)
        assert w_size == self.w_size and j_num == self.j_num and j_dim == self.j_dim and body_num == 1

        x = x.permute(0,3,1,2,4,5).contiguous() #--> [batch_size, 1, window_num, self.w_size, self.joint_num, j_dim]
        assert x.shape == (batch_size, body_num, w_num, w_size, j_num, j_dim)

        x = x.view(batch_size * body_num, w_num, w_size, j_num, j_dim)
        w_pad_mask = w_pad_mask.view(batch_size * body_num, w_num+1)
        # print("x shape:{} w_pad_mask shpe:{}".format(x.shape,w_pad_mask.shape))
        # print("x:",x[:2])
        x = self.s_forward(x)
        # print("spatial feature:",x[:2])
        x = c_forward(x)
        # print("clip feature:",x[:2])
        
        vx, v_cx = v_forward(x, w_pad_mask)

        # print("video feature:",vx[:2])
        x = vx
        x = x.view(batch_size, body_num, self.v_d_model)
        # print("x shape:",x.shape)
        # x = x.sum(1) / 2
        x = x.squeeze()
        # feed to FC layer for classifer
        if not self.return_feature:
            score = self.v_cls(x)
            # score = torch.sigmoid(score)
            # print("x",x)
            # print("score:",score)
            # print("score shape:",score.shape)
        else:
            score = x
            

        return score
    
        
