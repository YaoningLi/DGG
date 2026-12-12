import os
import time
import copy
import pickle
import logging

import numpy as np
import torch
from tqdm import tqdm
from sklearn import metrics

from .initializer import initializer
from utils import relu_evidence, EarlyStopping
from utils import utils as U
pairs_list = [(0, 1), (1, 3), (2, 4), (3, 5), (4, 6), (5, 11), (6, 5), (7, 5), (8, 6),
        (9, 7), (10, 8), (11, 12), (12, 6), (13, 11), (14, 12), (15, 13), (16, 14)]
pairs = np.array(pairs_list)

class Trainer(initializer):

    def training(self,epoch_num):
        self.model.train()
        num_sample = 0
        train_iter = tqdm(self.train_dataloader,dynamic_ncols=True)
        start_time = time.time()
        train_loss = []
        for num,(x,y) in enumerate(train_iter):
            self.optimizer.zero_grad()
            x = x.float().to(self.device)
            y = y.float().to(self.device)
            # x = x.double().to(self.device)
            # y = y.double().to(self.device)
            
            if self.pose_name == 'sktrans':
                x = self.preprocess_pose_ntu(x)
                
            if self.uncertainty:
                outputs = self.model(x)
                loss = self.uncertainty_loss(
                outputs, y.float(), epoch_num, self.num_classes, self.annealing_step, self.device
                )

                evidence = relu_evidence(outputs)
                alpha = evidence + 1
                prob = alpha / torch.sum(alpha, dim=1, keepdim=True)
                y_hat = prob#[:,1]
            else:
                y_hat = self.model(x)
                loss = self.loss(y_hat,y)
            
            loss.backward()
            self.optimizer.step()
            self.global_step += 1
            train_loss.append(loss.item())
            #calculating metric
            num_sample += x.size(0)
            train_acc = self.train_acc(y_hat,y)
            lr = self.optimizer.param_groups[0]['lr']
            train_iter.set_description('Train Loss:{:.4f}, LR:{}, Training Step Acc:{:.3f}'.format(loss.item(),lr,train_acc))
            if self.scalar_writer:
                self.scalar_writer.add_scalar('learning_rate', lr, self.global_step)
                self.scalar_writer.add_scalar('train_loss', loss.item(), self.global_step)
        epoch_acc = self.train_acc.compute()
        mean_loss = sum(train_loss) /len(train_loss)
        if self.scalar_writer:
            self.scalar_writer.add_scalar('train_acc', epoch_acc, self.global_step)
        logging.info('Epoch:{}/{},Train Acc:{:.3f},Mean train loss:{:.4f},Training time:{:.2f}'.format(epoch_num+1,self.max_epoch,epoch_acc,mean_loss,time.time()-start_time))
        return epoch_acc,mean_loss
    
    def eval(self,dataloader,epoch):
        self.model.eval()
        start_eval_time = time.time()
        with torch.no_grad():
            cm = np.zeros((self.num_classes,self.num_classes))
            eval_iter = tqdm(dataloader,dynamic_ncols=True)
            eval_loss = []
            for num,(x,y) in enumerate(eval_iter):
                x = x.float().to(self.device)
                y = y.float().to(self.device)
                # x = x.double().to(self.device)
                # y = y.double().to(self.device)
                if self.pose_name == 'sktrans':
                    x = self.preprocess_pose_ntu(x)
                if self.uncertainty:
                    #y = one_hot_embedding(y, self.num_classes)
                    outputs = self.model(x)

                    loss = self.uncertainty_loss(
                        outputs, y.float(), epoch, self.num_classes, self.annealing_step, self.device
                    )
                    evidence = relu_evidence(outputs)
                    alpha = evidence + 1
                    prob = alpha / torch.sum(alpha, dim=1, keepdim=True)
                    y_hat = prob#[:,1]
                else:
                    y_hat = self.model(x)
                    # y_hat = torch.sigmoid(y_hat)
                    loss = self.loss(y_hat, y)
                eval_loss.append(loss.item())
                eval_acc = self.val_acc(y_hat,y)
                y_pred = torch.max(y_hat,1)[1]
                y_label = torch.max(y,1)[1]
                for i in range(x.size(0)):
                    cm[y_label[i],y_pred[i]] += 1
                    
                # logging.info("Batch: {}/{}".format(num,len(dataloader)))
            mean_loss = sum(eval_loss) / len(eval_loss)   
            # eval_all_acc = self.val_acc.compute()
            # eval_all_acc = float(eval_all_acc.cpu().numpy())
            eval_p = cm[1,1] / (cm[1,1] + cm[0,1])
            eval_r = cm[1,1] / (cm[1,1] + cm[1,0])
            eval_f1 = (2 * eval_p *eval_r) / (eval_p + eval_r)
            eval_all_acc = (cm[1,1] + cm[0,0]) / (cm[0,0] + cm[0,1] + cm[1,1]+ cm[1,0])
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
            logging.info("Successful!")
        else:
            logging.info("Failed ...")
        logging.info('')
        logging.info("Starting test model ...")
        self.model.eval()
        self.args['test_error'] = False
        start_test_time = time.time()
        if self.args['test_error']:
            data_path = f'./data/{self.args["dataset"]}_data/error_data_True.pkl'
            label_path = f'./data/{self.args["dataset"]}_data/error_label_True.pkl'
            with open(f'./data/{self.args["dataset"]}_data/{self.args["dataset"]}_test.pkl','rb') as f:
                set_data = pickle.load(f)
            f.close()
            image_all = set_data['image']
            bbox_all = set_data['ori_bbox']
            with open(data_path,'rb') as f:
                data = pickle.load(f)
            f.close()
            with open(label_path,'rb') as f:
                label = pickle.load(f)
            f.close()
            tmp = {}
            for x,y in zip(data,label):
                y = y.tolist()
                num,i = x
                if num in tmp.keys():
                    tmp[num]['index'].append(i)
                    tmp[num]['label'].append(y)
                else:
                    tmp[num] = {'index':[i],'label':[y]}
            data = tmp
        prob_all,uncertainty_all,preds_all,label_all =[],[],[],[]
        with torch.no_grad():
            cm = np.zeros((self.num_classes,self.num_classes))
            test_iter = tqdm(self.test_dataloader,dynamic_ncols=True)
            test_loss = []
            error_x,error_y,error_image = [],[],[]
            result = []
            result_label = []
            for num,(x,y) in enumerate(test_iter):
                # image = image_all[self.args['bs']*num:self.args['bs']*num+self.args['bs'],...]
                # bboxes = bbox_all[self.args['bs']*num:self.args['bs']*num+self.args['bs'],...]
                if self.args['test_error']:
                    # print("test y",y)
                    if num in data.keys():
                        item = data[num]
                        indexs = item['index']
                        x = x[indexs,...]
                        y = y[indexs,...]
                        image = image[indexs,...]
                        bboxes = bboxes[indexs,...]
                        assert np.array(item['label'])[:,0].sum() == y.numpy()[:,0].sum()
                        assert np.array(item['label'])[:,1].sum() == y.numpy()[:,1].sum()
                    else:
                        continue
                # print('x size:',x.shape)
                src_x = copy.deepcopy(x)
                x = x.float().to(self.device)
                y = y.float().to(self.device)
                # x = x.double().to(self.device)
                # y = y.double().to(self.device)
                label_all.append(y.cpu().numpy())
                if self.pose_name == 'sktrans':
                    x = self.preprocess_pose_ntu(x)
                if self.uncertainty:
                    #y = one_hot_embedding(y, self.num_classes)
                    outputs = self.model(x)

                    loss = self.uncertainty_loss(
                        outputs, y.float(), 0, self.num_classes, self.annealing_step, self.device
                    )
                    evidence = relu_evidence(outputs)
                    alpha = evidence + 1
                    uncertainty = self.num_classes / torch.sum(alpha, dim=1, keepdim=True)
                    prob = alpha / torch.sum(alpha, dim=1, keepdim=True)
                    y_hat = prob#[:,1]
                    _, preds = torch.max(outputs, 1)
                    # prob = prob[:,1]
                    preds = preds.flatten()
                    preds_all.append(preds.cpu().numpy())
                    prob_all.append(prob.cpu().detach().numpy())
                    uncertainty_all.append(uncertainty.cpu().detach().numpy())
                else:
                    y_hat = self.model(x)
                    # y_hat = torch.sigmoid(y_hat)
                    loss = self.loss(y_hat, y)
                    y_hat_tmp = y_hat.cpu().numpy().tolist()
                test_loss.append(loss.item())
                if self.scalar_writer:
                    self.scalar_writer.add_scalar('test_loss_step', loss, num)
                test_acc = self.test_acc(y_hat,y)
                # result.append(y_hat.cpu().numpy())
                # result_label.append(y.cpu().numpy())
                y_pred = torch.max(y_hat,1)[1]
                y_label = torch.max(y,1)[1]
                for i in range(x.size(0)):
                    # if y_label[i] == y_pred[i] and y_label[i] == 1:
                    #     # print("num:{} i:{} label:{}".format(num,i,y[i]))
                    #     error_x.append(src_x[i])
                    #     error_y.append(y[i].cpu().numpy())
                    #     error_image.append((image[i],bboxes[i]))
                    cm[y_label[i],y_pred[i]] += 1
               
            if len(error_x) >= 0 and self.args['test_error']:
                save_path = f'./data/{self.args["dataset"]}_data/'
                # print("errorx:{},errory:{}".format(error_x,error_y))
                with open(save_path + f'sample_data_{self.args["test_error"]}.pkl','wb') as f:
                    pickle.dump(error_x,f)
                f.close()
                with open(save_path + f'sample_label_{self.args["test_error"]}.pkl','wb') as f:
                    pickle.dump(error_y,f)
                f.close()
                with open(save_path + f'sample_image_{self.args["test_error"]}.pkl','wb') as f:
                    pickle.dump(error_image,f)
                f.close()
                logging.info("Batch: {}/{}".format(num,len(self.test_dataloader)))
            
            mean_loss = sum(test_loss) / len(test_loss)   
            # test_all_acc = self.test_acc.compute()
            # auc = metrics.roc_auc_score(result_label,result)
            test_all_acc = (cm[1,1] + cm[0,0]) / (cm[0,0] + cm[0,1] + cm[1,1]+ cm[1,0])
            test_p = cm[1,1] / (cm[1,1] + cm[0,1])
            test_r = cm[1,1] / (cm[1,1] + cm[1,0])
            test_f1 = (2 * test_p *test_r) / (test_p + test_r)
            logging.info("Testing time:{:.2f}, Acc:{:.3f} ,Error_count:{} ,Precision:{:.3f}, Recall:{:.3f}, F1:{:.3f}".format(
                time.time()-start_test_time,test_all_acc,len(error_x),test_p,test_r,test_f1))
            logging.info("Test Confmat:{}".format(cm))
        if self.scalar_writer:
            self.scalar_writer.add_scalar('test_acc', test_all_acc, num)
            self.scalar_writer.add_scalar('test_loss', mean_loss, num)
        return prob_all,preds_all,uncertainty_all,label_all
    
    def extract(self):
        logging.info("Loading test model ...")
        checkpoint = U.load_checkpoint(self.args['work_dir'],self.model_name)
        if checkpoint:
            state = {k[7:] if k.startswith('module.') else k: v for k, v in checkpoint['model'].items()}
            self._raw_model().load_state_dict(state)
            logging.info("Successful!")
        else:
            logging.info("Failed ...")
        logging.info('')
        logging.info("Starting test model ...")
        self.model.eval()
        # self.args['test_error'] = True
        start_test_time = time.time()
        prob_all,uncertainty_all,preds_all,label_all =[],[],[],[]
        with torch.no_grad():
            iters = []
            train_iter = tqdm(self.train_dataloader,dynamic_ncols=True)
            test_iter = tqdm(self.test_dataloader,dynamic_ncols=True)
            val_iter = tqdm(self.val_dataloader,dynamic_ncols=True)
            iters += [train_iter,val_iter,test_iter]
            for iter_index,phase_iter in enumerate(iters):
                cm = np.zeros((self.num_classes,self.num_classes))
                print("iter index:{}".format(iter_index))
                test_loss = []
                error_x,error_y = [],[]
                result = []
                result_label = []
                for num,(x,y) in enumerate(phase_iter):
                    x = x.float().to(self.device)
                    y = y.float().to(self.device)
                    label_all.append(y.cpu().numpy())
                    if self.uncertainty:
                        #y = one_hot_embedding(y, self.num_classes)
                        outputs = self.model(x)

                        loss = self.uncertainty_loss(
                            outputs, y.float(), 0, self.num_classes, self.annealing_step, self.device
                        )
                        evidence = relu_evidence(outputs)
                        alpha = evidence + 1
                        uncertainty = self.num_classes / torch.sum(alpha, dim=1, keepdim=True)
                        prob = alpha / torch.sum(alpha, dim=1, keepdim=True)
                        y_hat = prob#[:,1]
                        _, preds = torch.max(outputs, 1)
                        # prob = prob[:,1]
                        preds = preds.flatten()
                        preds_all.append(preds.cpu().numpy())
                        prob_all.append(prob.cpu().detach().numpy())
                        uncertainty_all.append(uncertainty.cpu().detach().numpy())
                    else:
                        y_hat = self.model(x)
                        # y_hat = torch.sigmoid(y_hat)
                        loss = self.loss(y_hat, y)
                        y_hat_tmp = y_hat.cpu().numpy().tolist()
                        result.extend(y_hat_tmp)
                        result_label.extend(y.cpu().numpy().tolist())
                    test_loss.append(loss.item())
                    if self.scalar_writer:
                        self.scalar_writer.add_scalar('test_loss_step', loss, num)
                    test_acc = self.test_acc(y_hat,y)
                    y_pred = torch.max(y_hat,1)[1]
                    y_label = torch.max(y,1)[1]
                    for i in range(x.size(0)):
                        # if y_label[i] != y_pred[i]:
                            # error_x.append((num,i))
                            # error_y.append(y[i].cpu().numpy())
                        cm[y_label[i],y_pred[i]] += 1
                if iter_index == 0:
                    phase = 'train'
                    logging.info("phase:{} numsamples:{}".format(phase,len(result)))
                elif iter_index == 1:
                    phase = 'val'
                    logging.info("phase:{} numsamples:{}".format(phase,len(result)))
                else:
                    phase = 'test'
                    logging.info("phase:{} numsamples:{}".format(phase,len(result)))
                save_dir = f'./data/{self.args["dataset"]}_data'
                os.makedirs(save_dir, exist_ok=True)
                with open(os.path.join(save_dir, f"{self.args['model_type']}_{phase}_prediction_{self.uncertainty}.pkl"), 'wb') as f:
                    pickle.dump(result, f)
                with open(os.path.join(save_dir, f"{self.args['model_type']}_{phase}_label_{self.uncertainty}.pkl"), 'wb') as f:
                    pickle.dump(result_label, f)
                
                mean_loss = sum(test_loss) / len(test_loss)   
                test_all_acc = (cm[1,1] + cm[0,0]) / (cm[0,0] + cm[0,1] + cm[1,1]+ cm[1,0])
                test_p = cm[1,1] / (cm[1,1] + cm[0,1])
                test_r = cm[1,1] / (cm[1,1] + cm[1,0])
                test_f1 = (2 * test_p *test_r) / (test_p + test_r)
                logging.info("{} time:{:.2f}, Acc:{:.3f} ,Error_count:{} ,Precision:{:.3f}, Recall:{:.3f}, F1:{:.3f}".format(
                    phase,time.time()-start_test_time,test_all_acc,len(error_x),test_p,test_r,test_f1))
                logging.info("{} Confmat:{}".format(phase,cm))
        if self.scalar_writer:
            self.scalar_writer.add_scalar('test_acc', test_all_acc, num)
            self.scalar_writer.add_scalar('test_loss', mean_loss, num)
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
                           ,epoch,self.args['work_dir'],self.save_dir,self.model_name,mod='max')
            #Save model
            logging.info("Saving model for epoch:{}/{}".format(epoch+1,self.max_epoch))
            
            logging.info("Best eval acc:{:.2f}".format(best_state['acc']))
            logging.info('')
            #if epoch % 2 == 0:self.check_model_params()
            if early_stopping.early_stop:
                print("Early stopping")
                break
            # if self.adjust_mod == 'manar':
            #     self.scheduler(epoch)
            # else:
            self.scheduler.step()
        logging.info("Finish Training!")
        logging.info("")
        
        # logging.info("Starting Testing ...")
        # #TODO: Load best model
        # test_acc,test_loss,test_cm = self.eval(self.test_dataloader)
        # logging.info("Test acc:{} \n Confmat:{}".format(test_acc,test_cm))
        # logging.info("Finish Testing!")
        # logging.info("")
    
    def preprocess_pose_ntu(self,data):
        data = data.cpu()
        if self.pose_view == 'b':
            N, C, T, V, M = data.size()
            data = np.array(data)
            data_new = np.zeros([N, C, T, V, M],dtype=np.float32)
            data_new[:, :, :, 0:V+1, :] = data[:, :, :, pairs[:, 0], :] - data[:, :, :, pairs[:, 1], :]
            data = torch.from_numpy(data_new)

        if self.pose_view == 'bj':
            N, C, T, V, M = data.size()
            data = np.array(data)
            data_new = np.zeros([N, C, T, V, M], dtype=np.float32)
            data_new[:, :, :, 0:V+1, :] = data[:, :, :, pairs[:, 0], :] - data[:, :, :, pairs[:, 1], :]
            # pdb.set_trace()
            joint1 = data[:, :, :, pairs[:, 0], :]
            joint2 = data[:, :, :, pairs[:, 1], :]
            data = torch.cat((torch.from_numpy(data_new), torch.from_numpy(joint1), torch.from_numpy(joint2)), dim=1)

        if self.pose_view == 'm':
            data = np.array(data)
            data[:, :, :-1, :, :] = data[:, :, 1:, :, :] - data[:, :, :-1, :, :]
            data = np.delete(data, -1, 2)
            data = torch.from_numpy(data)
        data = data.to(self.device)
        return data
    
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