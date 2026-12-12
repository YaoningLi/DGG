import os
import time
import random
import pickle
import logging

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from torchmetrics import AUROC

from .initializer import initializer
from datasets import load_prediction
from utils import relu_evidence, EarlyStopping
from utils import utils as U
torch.manual_seed(52)
np.random.seed(52)
random.seed(52)
class Trainer(initializer):
        
    def training(self,epoch_num):
        self.model.train()
        num_sample = 0
        train_iter = tqdm(self.train_dataloader,dynamic_ncols=True)
        start_time = time.time()
        train_loss = []
        cm = np.zeros((self.num_classes,self.num_classes))
        for num,(x_all,y) in enumerate(train_iter):
            self.optimizer.zero_grad()
            x = x_all[0].float().to(self.device)
            x_pose = x_all[1].float().to(self.device)
            inputs = (x,x_pose)
            y = y.float().to(self.device)
               
            if self.uncertainty:
                outputs = self.model(inputs)
                loss = self.uncertainty_loss(
                    outputs, y.float(), epoch_num, self.num_classes, self.annealing_step, self.device
                )

                evidence = relu_evidence(outputs)
                alpha = evidence + 1
                prob = alpha / torch.sum(alpha, dim=1, keepdim=True)
                y_hat = prob
            else:
                y_hat = self.model(inputs)
                loss = self.loss(y_hat, y)
            
            loss.backward()
            self.optimizer.step()
            self.global_step += 1
            train_loss.append(loss.item())
            #calculating metric
            num_sample += x.size(0)
            train_acc = self.train_acc(y_hat,y)
            y_pred = torch.max(y_hat,1)[1]
            y_label = torch.max(y,1)[1]
            for i in range(x.size(0)):
                cm[y_label[i],y_pred[i]] += 1
                
            lr = self.optimizer.param_groups[-1]['lr']
            train_iter.set_description('Train Loss:{:.4f}, LR:{}, Training Step Acc:{:.3f}'.format(loss.item(),lr,train_acc))
            if self.scalar_writer:
                self.scalar_writer.add_scalar('learning_rate', lr, self.global_step)
                self.scalar_writer.add_scalar('train_loss', loss.item(), self.global_step)
        # epoch_acc = self.train_acc.compute()
        epoch_acc = (cm[1,1] + cm[0,0]) / (cm[0,0] + cm[0,1] + cm[1,1]+ cm[1,0])
        mean_loss = sum(train_loss) /len(train_loss)
        if self.scalar_writer:
            self.scalar_writer.add_scalar('train_acc', epoch_acc, self.global_step)
        logging.info('Epoch:{}/{},Train Acc_cm:{:.3f},Mean train loss:{:.4f},Training time:{:.2f}'.format(epoch_num+1,
                                                            self.max_epoch,epoch_acc,mean_loss,time.time()-start_time))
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
                if self.uncertainty:
                    outputs = self.model(inputs)

                    loss = self.uncertainty_loss(
                        outputs, y.float(), epoch, self.num_classes, self.annealing_step, self.device
                    )
                    evidence = relu_evidence(outputs)
                    alpha = evidence + 1
                    prob = alpha / torch.sum(alpha, dim=1, keepdim=True)
                    y_hat = prob
                else:
                    y_hat = self.model(inputs)
                    loss = self.loss(y_hat, y)
                eval_loss.append(loss.item())
                # eval_acc = self.val_acc(y_hat,y)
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
            logging.info("Evaluating time:{:.2f},Acc_cm:{:.3f},Precision:{:.3f}, Recall:{:.3f}, F1:{:.3f}, Mean Loss:{:.4f}".format(
                time.time()-start_eval_time,eval_all_acc,eval_p,eval_r,eval_f1,mean_loss))
        if self.scalar_writer:
            self.scalar_writer.add_scalar('eval_acc', eval_all_acc, self.global_step)
            self.scalar_writer.add_scalar('eval_loss', mean_loss, self.global_step)
        # print("eval all acc:",eval_all_acc)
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
        start_test_time = time.time()
        prob_all,uncertainty_all,preds_all,label_all =[],[],[],[]
        with torch.no_grad():
            cm = np.zeros((self.num_classes,self.num_classes))
            test_iter = tqdm(self.test_dataloader,dynamic_ncols=True)
            test_loss = []
            # error_x,error_y = [],[]
            for num,(x_all,y) in enumerate(test_iter):
                x = x_all[0].float().to(self.device)
                x_pose = x_all[1].float().to(self.device)
                inputs = (x,x_pose)
                y = y.float().to(self.device)
                label_all.append(y.cpu().numpy())
                if self.uncertainty:
                    #y = one_hot_embedding(y, self.num_classes)
                    outputs = self.model(inputs)

                    # loss = self.loss(
                    #     outputs, y.float(), self.current_epoch, self.num_classes, self.annealing_step, self.device
                    # )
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
                    y_hat = self.model(inputs)
                # test_loss.append(loss.item())
                # test_acc = self.test_acc(y_hat,y)
                y_pred = torch.max(y_hat,1)[1]
                y_label = torch.max(y,1)[1]
                for i in range(x.size(0)):
                    # if y_label[i] != y_pred[i]:
                        # error_x.append(x[i].detach().cpu.numpy())
                        # error_y.append(y[i].cpu.numpy())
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
            # test_all_acc = self.test_acc.compute()
            test_p = cm[1,1] / (cm[1,1] + cm[0,1])
            test_r = cm[1,1] / (cm[1,1] + cm[1,0])
            test_f1 = (2 * test_p *test_r) / (test_p + test_r)
            test_all_acc = (cm[1,1] + cm[0,0]) / (cm[0,0] + cm[0,1] + cm[1,1]+ cm[1,0])
            logging.info("Testing time:{:.2f}, Acc_cm:{:.3f},Precision:{:.3f}, Recall:{:.3f}, F1:{:.3f}".format(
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
                for num,(x_all,y) in enumerate(phase_iter):
                    x = x_all[0].float().to(self.device)
                    x_pose = x_all[1].float().to(self.device)
                    inputs = (x,x_pose)
                    y = y.float().to(self.device)
                    label_all.append(y.cpu().numpy())
                    if self.uncertainty:
                        #y = one_hot_embedding(y, self.num_classes)
                        outputs = self.model(inputs)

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
                        y_hat = self.model(inputs)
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
                pred_tag = self.args.get('pred_tag', '')
                save_dir = f'./data/{self.args["dataset"]}_data'
                os.makedirs(save_dir, exist_ok=True)
                pred_path = os.path.join(save_dir, f"{self.args['model_type']}_{phase}_prediction{pred_tag}_{self.uncertainty}.pkl")
                label_path = os.path.join(save_dir, f"{self.args['model_type']}_{phase}_label{pred_tag}_{self.uncertainty}.pkl")
                logging.info("save path: %s", pred_path)
                with open(pred_path, 'wb') as f:
                    pickle.dump(result, f)
                with open(label_path, 'wb') as f:
                    pickle.dump(result_label, f)
                
                mean_loss = sum(test_loss) / len(test_loss)   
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
    
    def decision_with_thresh(self):
        phases = ['train', 'val', 'test']
        decision_cfg = self.args.get('decision', {})
        model_type = decision_cfg.get('fusion_model_type', 'two_branch')
        pred_tag = decision_cfg.get('pred_tag', '')
        solver = decision_cfg.get('solver', 'lbfgs')
        multi_class = decision_cfg.get('multi_class', 'multinomial')
        C = decision_cfg.get('C', 1.0)
        max_iter = decision_cfg.get('max_iter', 50000)

        for phase in phases:
            logist_data, label, ori_label = load_prediction(
                self.args['dataset'],
                phase,
                model_type=model_type,
                uncertainty=self.args.get('uncertainty', False),
                pred_tag=pred_tag,
            )
            if phase == 'train':
                shuffle_idx = np.arange(logist_data.shape[0])
                np.random.shuffle(shuffle_idx)
                model = LogisticRegression(
                    random_state=0,
                    C=C,
                    solver=solver,
                    n_jobs=-1,
                    multi_class=multi_class,
                    verbose=0,
                    max_iter=max_iter,
                    class_weight='balanced',
                ).fit(logist_data, label)
            else:
                prob = model.predict_proba(logist_data)
                thresh = (np.mean(prob[:, 0] + prob[:, 1])) / 2
                logging.info("thresh: %.4f", thresh)
                prob = np.argmax(prob, axis=1)
                count_0 = 0
                count_1 = 0
                count_2 = 0
                new_result = np.zeros((prob.shape[0], 2))
                cm = np.zeros((self.num_classes, self.num_classes))
                for i in range(prob.shape[0]):
                    context_prob = logist_data[i][:2]
                    pose_prob = logist_data[i][2:]

                    logist_result = prob[i]
                    if logist_result == 0:
                        count_0 += 1
                        new_result[i, :] = context_prob
                    elif logist_result == 1:
                        count_1 += 1
                        new_result[i, :] = pose_prob
                    else:
                        count_2 += 1
                        new_result[i, :] = context_prob
                auc = metrics.roc_auc_score(ori_label, new_result)
                result = np.argmax(new_result, axis=-1)
                ori_label = np.argmax(ori_label, axis=-1)

                samples = []
                for idx, ori_lbl in enumerate(ori_label):
                    if label[idx] == 1:
                        deci_result = new_result[idx]
                        rec = {'num': idx, 'ori_label': ori_lbl, 'decision_label': deci_result}
                        samples.append(rec)

                sample_dir = './data/sample_for_paper'
                logistic_dir = os.path.join(self.args['work_dir'], 'logisticmodel')
                os.makedirs(sample_dir, exist_ok=True)
                os.makedirs(logistic_dir, exist_ok=True)

                with open(os.path.join(sample_dir, f'{self.args["dataset"]}_test_treperror_decisionresult.pkl'), 'wb') as f:
                    pickle.dump(samples, f)
                with open(os.path.join(logistic_dir, f'{self.args["dataset"]}_trepe_{model_type}.pkl'), 'wb') as f:
                    pickle.dump(model, f)

                for j in range(new_result.shape[0]):
                    cm[ori_label[j], result[j]] += 1
                p = cm[1, 1] / (cm[1, 1] + cm[0, 1])
                r = cm[1, 1] / (cm[1, 1] + cm[1, 0])
                f1 = (2 * p * r) / (p + r)
                acc = (cm[1, 1] + cm[0, 0]) / (cm[0, 0] + cm[0, 1] + cm[1, 1] + cm[1, 0])
                logging.info("0 benefit count: %d | 1 benefit count: %d | 2 benefit count: %d", count_0, count_1, count_2)
                logging.info(f"{phase} Acc:{acc:.4f}, Precision:{p:.4f}, Recall:{r:.4f}, F1:{f1:.4f}, AUC:{auc:.4f}")
                logging.info(f"Confmat:\n{cm}")
                
        
            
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