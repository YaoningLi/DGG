import time
import random
import pickle
import logging

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .initializer import initializer
from utils import relu_evidence, EarlyStopping
from utils import utils as U
torch.manual_seed(52)
np.random.seed(52)
random.seed(52)
class Trainer(initializer):

    def _process_one_epoch(self,x,y):
        b,d = y.shape
        weight = self.weight.view(1,-1).repeat(b,1)
        loss_w = F.sigmoid(weight)
        # loss1 = loss1.repeat(b,1)
        outputs,context_output,pose_output = self.model(x,loss_w,1-loss_w)
        evidence = relu_evidence(outputs)
        alpha = evidence + 1
        alpha = alpha / torch.sum(alpha, dim=1, keepdim=True)
        context_output_w,pose_output_w,alpha= context_output.detach(),pose_output.detach(),alpha.detach()
        pose_data = x[1]
        x_conf = pose_data[:,0,:,:,2]
        B,T,V = x_conf.size()
        x_conf = x_conf.permute((0,2,1)).contiguous().view(B*V,T)
        x_conf = x_conf.mean(-1)
        x_conf = x_conf.view(B,V)
        x_std = torch.std(pose_data[:,0,:,:,:2].contiguous().view(B*T,V*2),axis=1)
        x_std = x_std.view(B,T)
        inputs_decision = torch.cat([alpha,x_conf,x_std],dim=-1)
        bias = self.decision(inputs_decision,train=False)

        loss1 = F.sigmoid(loss_w+bias)
        
        y_hat =loss1*context_output_w+(1-loss1)*pose_output_w
        # loss = self.loss(context_output, y) + self.loss(pose_output,y)
        
        return y_hat
    
    def process_one_epoch(self,x,y,current_epoch,mod='train'):
        if mod == 'test' or mod == 'val':
            return self._process_one_epoch(x,y)
        b,d = y.shape
        #Sigmoid&&reshape weight
        loss1 = F.sigmoid(self.weight).view(1,-1)
        loss1 = loss1.repeat(b,1)

        output,context_output,pose_output = self.model(x,loss1,1-loss1)
        
        evidence = relu_evidence(output)
        alpha = evidence + 1
        alpha = alpha / torch.sum(alpha, dim=1, keepdim=True)
        loss_w = self.uncertainty_loss(output,y.float(), current_epoch, self.num_classes, 
                                        self.annealing_step, self.device)
        # loss_w.backward()
        loss_w.backward()
        self.opt_w.step()
        self.opt_w.zero_grad()
        
        loss1 = F.sigmoid(self.weight).view(1,-1)
        y = y.detach()
        loss1 = loss1.repeat(b,1)
        context_output_w,pose_output_w,alpha= context_output.detach(),pose_output.detach(),alpha.detach()
        
        pose_data = x[1]
        x_conf = pose_data[:,0,:,:,2]
        B,T,V = x_conf.size()
        x_conf = x_conf.permute((0,2,1)).contiguous().view(B*V,T)
        x_conf = x_conf.mean(-1)
        x_conf = x_conf.view(B,V)
        x_std = torch.std(pose_data[:,0,:,:,:2].contiguous().view(B*T,V*2),axis=1)
        x_std = x_std.view(B,T)
        inputs_decision = torch.cat([alpha,x_conf,x_std],dim=-1)
        bias = self.decision(inputs_decision)
        loss1 = F.sigmoid(loss1+bias)
        # print("train weight shape:{},bias shape:{}".format(self.weight.shape,self.bias.shape))
        # print("train loss1(weight+bias):",loss1.shape)
        loss_bias = self.uncertainty_loss(loss1*context_output_w+(1-loss1)*pose_output_w,y.float(), current_epoch, self.num_classes, 
                                          self.annealing_step, self.device)
        loss_bias.backward()
        self.opt_bias.step()
        self.opt_bias.zero_grad()
        
        return loss1,context_output,pose_output,loss_w.detach().cpu().numpy(),loss_bias.detach().cpu().numpy()
        
    def training(self,epoch_num):
        self.model.train()
        num_sample = 0
        train_iter = tqdm(self.train_dataloader,dynamic_ncols=True)
        start_time = time.time()
        train_loss = []
        loss_w_list,loss_bias_list = [],[]
        cm = np.zeros((self.num_classes,self.num_classes))
        for num,(x_all,y) in enumerate(train_iter):
            self.optimizer.zero_grad()
            x = x_all[0].float().to(self.device)
            x_pose = x_all[1].float().to(self.device)
            inputs = (x,x_pose)
            y = y.float().to(self.device)
               
            w,c_o,p_o,loss_w,loss_bias = self.process_one_epoch(inputs,y,epoch_num,mod='train')
            loss = self.loss(c_o,y) + self.loss(p_o,y)
            y_hat = w * c_o + (1-w) * p_o
            
            loss.backward()
            self.optimizer.step()
            self.global_step += 1
            train_loss.append(loss.item())
            loss_w_list.append(loss_w.item())
            loss_bias_list.append(loss_bias)
            #calculating metric
            num_sample += x.size(0)
            y_pred = torch.max(y_hat,1)[1]
            y_label = torch.max(y,1)[1]
            for i in range(x.size(0)):
                cm[y_label[i],y_pred[i]] += 1
            train_acc = self.train_acc(y_hat,y)
            lr = self.optimizer.param_groups[-1]['lr']
            train_iter.set_description('Train Loss:{:.4f}, LR:{}, Training Step Acc:{:.3f}'.format(loss.item(),lr,train_acc))
            if self.scalar_writer:
                self.scalar_writer.add_scalar('learning_rate', lr, self.global_step)
                self.scalar_writer.add_scalar('train_loss', loss.item(), self.global_step)
        # epoch_acc = self.train_acc.compute()
        epoch_acc = (cm[1,1] + cm[0,0]) / (cm[0,0] + cm[0,1] + cm[1,1]+ cm[1,0])
        mean_loss = sum(train_loss) /len(train_loss)
        mean_loss_w = sum(loss_w_list) / len(loss_w_list)
        mean_loss_bias = sum(loss_bias_list) / len(loss_bias_list)
        if self.scalar_writer:
            self.scalar_writer.add_scalar('train_acc', epoch_acc, self.global_step)
        logging.info('Epoch:{}/{},Train Acc:{:.3f},Mean train loss:{:.4f}, Mean loss_w:{:.4f}, Mean loss_bias:{:.4f}, Training time:{:.2f}'.format(epoch_num+1,
                                                            self.max_epoch,epoch_acc,mean_loss,mean_loss_w,mean_loss_bias,time.time()-start_time))
        return epoch_acc,mean_loss
    
    def eval(self,dataloader,epoch):
        self.model.eval()
        start_eval_time = time.time()
        with torch.no_grad():
            cm = np.zeros((self.num_classes,self.num_classes))
            eval_iter = tqdm(dataloader,dynamic_ncols=True)
            eval_loss = []
            for num,(x_all,y) in enumerate(eval_iter):
                x = x_all[0].float().to(self.device)
                x_pose = x_all[1].float().to(self.device)
                inputs = (x,x_pose)
                y = y.float().to(self.device)
                y_hat = self.process_one_epoch(inputs,y,epoch,mod='val')
                loss = self.loss(y_hat, y)
                eval_loss.append(loss.item())
                eval_acc = self.val_acc(y_hat,y)
                y_pred = torch.max(y_hat,1)[1]
                y_label = torch.max(y,1)[1]
                for i in range(x.size(0)):
                    cm[y_label[i],y_pred[i]] += 1
                    
                # logging.info("Batch: {}/{}".format(num,len(dataloader)))
            mean_loss = sum(eval_loss) / len(eval_loss)   
            eval_all_acc = (cm[1,1] + cm[0,0]) / (cm[0,0] + cm[0,1] + cm[1,1]+ cm[1,0])
            eval_p = cm[1,1] / (cm[1,1] + cm[0,1])
            eval_r = cm[1,1] / (cm[1,1] + cm[1,0])
            eval_f1 = (2 * eval_p *eval_r) / (eval_p + eval_r)
            logging.info("Evaluating time:{:.2f}, Acc:{:.3f} , Precision:{:.3f}, Recall:{:.3f}, F1:{:.3f}, Mean Loss:{:.4f}".format(
                time.time()-start_eval_time,eval_all_acc,eval_p,eval_r,eval_f1,mean_loss))
        if self.scalar_writer:
            self.scalar_writer.add_scalar('eval_acc', eval_all_acc, self.global_step)
            self.scalar_writer.add_scalar('eval_loss', mean_loss, self.global_step)
        print("eval all acc:",eval_all_acc)
        return eval_all_acc,mean_loss,cm

    def test(self):
        logging.info("Loading test model ...")
        checkpoint = U.load_checkpoint(self.args['work_dir'],self.model_name)
        if checkpoint:
            state = {k[7:] if k.startswith('module.') else k: v for k, v in checkpoint['model'].items()}
            self._raw_model().load_state_dict(state)
            self.decision.load_state_dict(checkpoint['bias'])
            self.weight = checkpoint['weight'].to(self.device)
            logging.info("Successful!")
        else:
            logging.info("Failed ...")
        logging.info('')
        
        logging.info("Starting test model ...")
        self.model.eval()
        start_test_time = time.time()
        prob_all,uncertainty_all,preds_all,label_all =[],[],[],[]
        with torch.no_grad():
            cm = np.zeros((self.num_classes,self.num_classes))
            test_iter = tqdm(self.test_dataloader,dynamic_ncols=True)
            test_loss = []
            error_x,error_y = [],[]
            for num,(x_all,y) in enumerate(test_iter):
                x = x_all[0].float().to(self.device)
                x_pose = x_all[1].float().to(self.device)
                inputs = (x,x_pose)
                y = y.float().to(self.device)
                label_all.append(y.cpu().numpy())
                y_hat = self.process_one_epoch(inputs,y,0,mod='test')
                # test_loss.append(loss.item())
                # test_acc = self.test_acc(y_hat,y)
                y_pred = torch.max(y_hat,1)[1]
                y_label = torch.max(y,1)[1]
                for i in range(x.size(0)):
                    # if y_label[i] != y_pred[i]:
                    #     error_x.append(x[i].detach().cpu.numpy())
                    #     error_y.append(y[i].cpu.numpy())
                    cm[y_label[i],y_pred[i]] += 1
            # if len(error_x) >= 0:
            #     save_path = f'./data/{self.args["dataset"]}/'
            #     with open(save_path + 'error_data.pkl','rb') as f:
            #         pickle.dump(f,error_x)
            #     f.close()
            #     with open(save_path + 'error_label.pkl','rb') as f:
            #         pickle.dump(f,error_y)
            #     f.close()
                # logging.info("Batch: {}/{}".format(num,len(self.test_dataloader)))
            # mean_loss = sum(test_loss) / len(test_loss)   
            test_all_acc = (cm[1,1] + cm[0,0]) / (cm[0,0] + cm[0,1] + cm[1,1]+ cm[1,0])
            test_p = cm[1,1] / (cm[1,1] + cm[0,1])
            test_r = cm[1,1] / (cm[1,1] + cm[1,0])
            test_f1 = (2 * test_p *test_r) / (test_p + test_r)
            logging.info("Testing time:{:.2f}, Acc:{:.3f} , Precision:{:.3f}, Recall:{:.3f}, F1:{:.3f}".format(
                time.time()-start_test_time,test_all_acc,test_p,test_r,test_f1))
            logging.info("Test Confmat:{}".format(cm))
        if self.scalar_writer:
            self.scalar_writer.add_scalar('test_acc', test_all_acc, self.global_step)
            # self.scalar_writer.add_scalar('test_loss', mean_loss, self.global_step)
        return prob_all,preds_all,uncertainty_all,label_all
    
    def start(self):
        start_time = time.time()
        early_stopping = EarlyStopping(patience=self.args['patience'], verbose=True)
        start_epoch = 0
        best_state = {"acc":0,"loss":-1,"cm":0}
        if self.resume:
            logging.info("Loading checkpoint")
            checkpoint = U.load_checkpoint(self.args['work_dir'])
            state = {k[7:] if k.startswith('module.') else k: v for k, v in checkpoint['model'].items()}
            self._raw_model().load_state_dict(state)
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.scheduler.load_state_dict(checkpoint['scheduler'])
            start_epoch = checkpoint["epoch"]
            best_state.update(checkpoint['best_state'])
            self.global_step = start_epoch * len(self.train_dataloader)
            logging.info("Start epoch:{}".format(start_epoch+1))
            logging.info("Best Acc:{:.2f}".format(best_state['acc']))
            logging.info("Successful!")
            logging.info('')
            
        #Training
        logging.info("Starting Traning ...")
        for epoch in range(start_epoch,self.max_epoch):
            
            train_acc,train_loss = self.training(epoch)
            
            logging.info("Evaluating for epoch:{}/{}".format(epoch +1,self.max_epoch))
            eval_acc,eval_loss,cm = self.eval(self.val_dataloader,epoch)
            if eval_acc > best_state['acc']:
                best_state.update({"acc":eval_acc,"loss":eval_loss,"cm":cm})
            early_stopping(eval_acc, self.model.state_dict(),best_state, self.optimizer.state_dict(),self.scheduler.state_dict()
                           ,epoch,self.args['work_dir'],self.save_dir,self.model_name,weight=self.weight,bias=self.decision.state_dict(),mod='max')
            #Save model
            logging.info("Saving model for epoch:{}/{}".format(epoch+1,self.max_epoch))
            
            logging.info("Best eval acc:{:.2f}".format(best_state['acc']))
            logging.info('')
            #if epoch % 2 == 0:self.check_model_params()
            if early_stopping.early_stop:
                print("Early stopping")
                break
            if self.adjust_mod == 'manar':
                self.scheduler(epoch)
            else:
                self.scheduler.step()
        logging.info("Finish Training!")
        logging.info("")
        
        # logging.info("Starting Testing ...")
        # #TODO: Load best model
        # test_acc,test_loss,test_cm = self.eval(self.test_dataloader)
        # logging.info("Test acc:{} \n Confmat:{}".format(test_acc,test_cm))
        # logging.info("Finish Testing!")
        # logging.info("")
    
    def adjust_learning_rate(self,optimizer, epoch, args, decision=False):
        # lr = args.learning_rate * (0.2 ** (epoch // 2))
        if decision:
            for param_group in optimizer.param_groups:
                param_group['lr'] = param_group['lr'] / 3
            print('Updating learning rate to {}'.format(param_group['lr']))
            return
        if args['lradj']=='type1':
            lr_adjust = {epoch: args['lr'] * (0.5 ** ((epoch-1) // 1))}
        elif args['lradj']=='type2':
            lr_adjust = {
                2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 
                10: 5e-7, 15: 1e-7, 20: 5e-8
            }
        if epoch in lr_adjust.keys():
            lr = lr_adjust[epoch]
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            print('Updating learning rate to {}'.format(lr))