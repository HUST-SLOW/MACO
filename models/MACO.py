import os
import csv
import json
import shutil
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets.data_utils import get_class_splits, get_datasets, get_pseudo_label_weights
from datasets.transform import get_transform, ContrastiveLearningViewGenerator
from utils.general_utils import AverageMeter, init_experiment
from utils.cluster_and_log_utils import log_accs_from_preds
from models.modules.load_backbone import load_backbone
from models.loss._distill_loss import DistillLoss
from models.loss._contrastive_loss import info_nce_logits, SupConLoss
from models.modules._classifier import get_params_groups, MultiHead
import warnings
warnings.filterwarnings("ignore")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class MACO():
    def __init__(self, args):
        self.args = args

    def maco_init(self, classifier_dim_list=None):
        """
        Initialize datasets, model architecture and training parameters.
        """
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.args = get_class_splits(self.args)
        setup_seed(self.args.seed)

        self.args.base_category = self.args.base_data_path.split('/')[-1]
        self.args.num_labeled_classes = len(self.args.train_classes)
        self.args.num_unlabeled_classes = len(self.args.unlabeled_classes)
        if self.args.unknown_tag:
            self.args.num_unlabeled_classes = 20
        self.args.image_size = 224
        self.args.feat_dim = 768
        self.args.num_mlp_layers = 3
        self.args.mlp_out_dim = self.args.num_labeled_classes + self.args.num_unlabeled_classes
        self.args.interpolation = 3
        self.args.crop_pct = 0.875 

        init_experiment(self.args, runner_name=[self.args.runner_name])
        torch.backends.cudnn.benchmark = True
        self.train_loader, self.test_loader = self.load_datasets()
        self.model = self.load_model(classifier_dim_list)
        self.args.logger.info('model build')
    

    def load_model(self, classifier_dim_list=None):
        """
        Load the model consisting of Dual-Enhanced Vision Transformer (DEViT) and projector 
        """
        # load DEViT model
        DEViT = load_backbone(self.args.pretrained_backbone, amap_layers=self.args.amap_layers)
        # Only the blocks from grad_from_block onward are fine-tuned, while the earlier layers remain frozen.
        for m in DEViT.parameters():
            m.requires_grad = False
        for name, m in DEViT.named_parameters():
            if 'block' in name:
                block_num = int(name.split('.')[1])
                if block_num >= self.args.grad_from_block:
                    m.requires_grad = True
        # load projector
        projector = MultiHead(in_dim=self.args.feat_dim, out_dim=self.args.mlp_out_dim, nlayers=self.args.num_mlp_layers, n_head=self.args.n_head, classifier_dim_list=classifier_dim_list, base_num=self.args.num_labeled_classes)
        model = nn.Sequential(DEViT, projector).to(self.device)
        return model


    def load_datasets(self):
        """
        load the train dataloader and test dataloader
        """
        train_transform, test_transform = get_transform(image_size=self.args.image_size, args=self.args)
        train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=self.args.n_views)
        train_dataset, test_dataset = get_datasets(train_transform, test_transform, self.args)
        # --------------------
        # SAMPLER
        # Sampler which balances labelled and unlabelled examples in each batch
        # --------------------
        label_len = len(train_dataset.labelled_dataset)
        unlabelled_len = len(train_dataset.unlabelled_dataset)
        sample_weights = [1 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
        sample_weights = torch.DoubleTensor(sample_weights)
        sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_dataset), replacement=True)

        train_loader = DataLoader(train_dataset, num_workers=self.args.num_workers, batch_size=self.args.batch_size, shuffle=False,
                            sampler=sampler, drop_last=False, pin_memory=False)
        test_loader = DataLoader(test_dataset, num_workers=self.args.num_workers,
                                        batch_size=self.args.batch_size, shuffle=False, pin_memory=False)

        return train_loader, test_loader


    def test(self, epoch, save_name, loss_list, test_type=False):
        """                                                                                        
        Predict all unlabeled images and calculate NMI, ARI, and F1 scores.
        Args:
            epoch: [int]. Current epoch.
            save_name: [str]. Name of the saved file.
            loss_list: [list]. List containing the loss values, one for each head.
        """
        self.model.eval()

        # Find the index of the head with the minimum loss
        min_loss = min(loss_list)
        min_indices = [index for index, value in enumerate(loss_list) if value == min_loss]

        targets, idxs, img_paths = [], [], []
        preds_dict = defaultdict(list)
        mask = np.array([])

        # Iterate over test data loader to process each batch of unlabeled images
        for batch_idx, batch in enumerate(tqdm(self.test_loader)):
            images, label, uq_idx, image_path, anomaly_map, amap_path = batch
            images = images.cuda(non_blocking=True)
            anomaly_map = anomaly_map.cuda(non_blocking=True)
            with torch.no_grad():
                DEViT, projector = self.model
                cls_token, acls_loss = DEViT(images, anomaly_map)
                _, logits, _ = projector(cls_token)
                for i in range(self.args.n_head):
                    sof_logit = F.softmax(logits[i], dim=-1)
                    sof_logit[:, :self.args.num_labeled_classes] = 0
                    sof_logit[:, self.args.num_labeled_classes:] /= sof_logit[:, self.args.num_labeled_classes:].sum(dim=-1, keepdim=True)
                    preds_dict[i].extend(sof_logit.argmax(1).cpu().numpy())
                targets.append(label.cpu().numpy())
                idxs.append(uq_idx.cpu().numpy())
                img_paths.extend(image_path)
                mask = np.append(mask, np.array([True if x.item() in range(len(self.args.train_classes)) else False for x in label]))

        targets = np.concatenate(targets)
        idxs = np.concatenate(idxs)
        img_paths = np.array(img_paths)
        NMI_ls, ARI_ls, F1_ls, MAPE_list, UPS_list = [], [], [], [], []
        # Evaluate predictions for each head
        for i in range(self.args.n_head):
            preds = np.array(preds_dict[i])
            dic, NMI, ARI, F1, MAPE, UPS = log_accs_from_preds(y_true=targets, y_pred=preds, mask=mask,
                                                            T=epoch, save_name=save_name,
                                                            args=self.args, idxs=idxs, img_paths=img_paths)
            NMI_ls.append(NMI)
            ARI_ls.append(ARI)
            F1_ls.append(F1)
            MAPE_list.append(MAPE)
            UPS_list.append(UPS)
            # Log results if it's the min loss head
            if self.args.unknown_tag:
                self.args.logger.info('Head {} ({:.4f}) || NMI {:.4f} | ARI {:.4f} | F1 {:.4f} | MAPE {:.4f} | UPS {:.4f}'.format(i, loss_list[i], NMI, ARI, F1, MAPE, UPS))
                if i in min_indices:
                    NMI_final, ARI_final, F1_final, MAPE_final, UPS_final = NMI, ARI, F1, MAPE, UPS
                    target_values, _ = np.unique(targets.squeeze(), return_counts=True)
                    target_num = len(target_values)
                    pred_values, _ = np.unique(preds.squeeze(), return_counts=True)
                    pred_num = len(pred_values)
                    self.args.logger.info('target_num: {} | pred_num {}'.format(target_num, pred_num))
            else:
                self.args.logger.info('Head {} ({:.4f}) || NMI {:.4f} | ARI {:.4f} | F1 {:.4f}'.format(i, loss_list[i], NMI, ARI, F1))
                if i in min_indices:
                    NMI_final, ARI_final, F1_final = NMI, ARI, F1
        
        if self.args.unknown_tag:
            self.args.logger.info('NMI {:.4f} | ARI {:.4f} | F1 {:.4f} | MAPE {:.4f} | UPS {:.4f}'.format(NMI_final, ARI_final, F1_final, MAPE_final, UPS_final))
        else:
            self.args.logger.info('NMI {:.4f} | ARI {:.4f} | F1 {:.4f}'.format(NMI_final, ARI_final, F1_final))
        
        # save csv
        if epoch + 1 == self.args.epochs or test_type:
            # store NMI, ARI, F1 in results.csv
            filename = os.path.join('outputs', self.args.runner_name, 'metrics.csv')
            if self.args.unknown_tag:
                if not os.path.exists(filename):
                    with open(filename, 'w') as file:
                        writer = csv.writer(file)
                        writer.writerow(['category', 'NMI', 'ARI', 'F1', 'MAPE', 'UPS'])
                        writer.writerow([self.args.category, NMI_final, ARI_final, F1_final, MAPE_final, UPS_final])
                        # else write after the csv
                else:
                    with open(filename, 'a') as file:
                        writer = csv.writer(file)
                        writer.writerow([self.args.category, NMI_final, ARI_final, F1_final, MAPE_final, UPS_final])
            else:
                if not os.path.exists(filename):
                    with open(filename, 'w') as file:
                        writer = csv.writer(file)
                        writer.writerow(['category', 'NMI', 'ARI', 'F1'])
                        writer.writerow([self.args.category, NMI_final, ARI_final, F1_final])
                        # else write after the csv
                else:
                    with open(filename, 'a') as file:
                        writer = csv.writer(file)
                        writer.writerow([self.args.category, NMI_final, ARI_final, F1_final])


    def train(self, epoch, optimizer, cluster_criterion):
        """
        Args:
            epoch: [int]. Current epoch.
            optimizer: [torch.optim]. Optimizer for the model.
            cluster_criterion: [torch.nn]. pseudo label clustering criterion.
        Returns:
            cluster_loss_head: [list]. List containing the cluster loss values for each head.
            loss_record: [AverageMeter]. Average loss value.
        """
        loss_record = AverageMeter()
        cluster_loss_for_test = defaultdict(list)
        total_loss = 0

        # get anomaly score json file (PLC module in AnomalyNCD)
        json_path = os.path.join(self.args.novel_data_path, 'scores_json', self.args.category+'.json')
        if os.path.exists(json_path):
            anomaly_score_json = json.load(open(json_path, 'r'))
        else:
            anomaly_score_json = None

        self.model.train()
        for batch_idx, batch in enumerate(self.train_loader):
            images, class_labels, image_path, anomaly_map, amap_path = batch

            # Generate pseudo-label weights for pseudo-label correction (PLC module in AnomalyNCD)
            sample_weights, mask_lab = get_pseudo_label_weights(image_path, self.args.anomaly_thred, self.args.base_category, anomaly_score_json)

            # copy the sample weights for another view.
            sample_weights = sample_weights * 2
            sample_weights = torch.tensor(sample_weights).cuda(non_blocking=True)

            # to ensure that the training batch contains base and novel samples.
            if (torch.any(mask_lab) and not torch.all(mask_lab)):
                class_labels, mask_lab = class_labels.cuda(non_blocking=True), mask_lab.cuda(non_blocking=True).bool()
                images = torch.cat(images, dim=0).cuda(non_blocking=True)
                anomaly_map = torch.cat(anomaly_map, dim=0).cuda(non_blocking=True)

                DEViT, projector = self.model
                # DEViT extracts class tokens from input images using provided anomaly maps.
                student_cls_token, acls_loss = DEViT(images, anomaly_map)
                # The extracted class tokens are then passed through the projector.
                student_proj, student_out, orthogonal_loss = projector(student_cls_token)
                teacher_out = [student_out[i].detach() for i in range(self.args.n_head)]

                # unsupervised contrastive loss
                contrastive_logits, contrastive_labels = info_nce_logits(features=student_proj)
                contrastive_loss = torch.nn.CrossEntropyLoss()(contrastive_logits, contrastive_labels)

                # supervised contrastive loss
                student_proj = torch.cat([f[mask_lab].unsqueeze(1) for f in student_proj.chunk(2)], dim=1)
                student_proj = torch.nn.functional.normalize(student_proj, dim=-1)
                sup_con_labels = class_labels[mask_lab]
                sup_con_loss = SupConLoss()(student_proj, labels=sup_con_labels)

                # classification loss
                n_head = len(student_out)
                cls_loss = 0
                cluster_loss = 0
                pstr = ''
                for i in range(n_head):
                    student_out_i = student_out[i]
                    teacher_out_i = teacher_out[i]
                    sup_logits = torch.cat([f[mask_lab] for f in (student_out_i / 0.1).chunk(2)], dim=0)
                    sup_labels = torch.cat([class_labels[mask_lab] for _ in range(2)], dim=0)
                    cls_loss_head = nn.CrossEntropyLoss()(sup_logits, sup_labels)
                    cls_loss += cls_loss_head
                    
                    # pseudo label classification loss
                    student_out_unlabel = torch.cat([f[~mask_lab] for f in (student_out_i).chunk(2)], dim=0)
                    teacher_out_unlabel = torch.cat([f[~mask_lab] for f in (teacher_out_i).chunk(2)], dim=0)

                    avg_probs = (student_out_unlabel / 0.1).softmax(dim=1).mean(dim=0)
                    me_max_loss = - torch.sum(torch.log(avg_probs**(-avg_probs))) + math.log(float(len(avg_probs)))
                    head_cluster_loss = cluster_criterion(student_out_unlabel, teacher_out_unlabel, epoch, sample_weights)+ self.args.memax_weight * me_max_loss
                    cluster_loss += head_cluster_loss
                    cluster_loss_for_test[i].append(head_cluster_loss.item())

                cls_loss /= n_head
                cluster_loss /= n_head

                pstr += f'cls_loss: {cls_loss.item():.4f} '
                pstr += f'cluster_loss: {cluster_loss.item():.4f} '
                pstr += f'sup_con_loss: {sup_con_loss.item():.4f} '
                pstr += f'contrastive_loss: {contrastive_loss.item():.4f} '
                pstr += f'a-cls_loss: {acls_loss.item():.4f} '
                pstr += f'classifier_loss: {orthogonal_loss.item():.4f} '

                loss = 0
                loss += (1 - self.args.sup_weight) * cluster_loss + self.args.sup_weight * cls_loss
                loss += (1 - self.args.sup_weight) * contrastive_loss + self.args.sup_weight * sup_con_loss
                loss += acls_loss
                loss += orthogonal_loss
                loss_record.update(loss.item(), class_labels.size(0))

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

                if batch_idx % self.args.print_freq == 0:
                    self.args.logger.info('Epoch: [{}][{}/{}]\t loss {:.5f}\t {}'
                                .format(epoch, batch_idx, len(self.train_loader), loss.item(), pstr))

                cluster_loss_head = [0]*self.args.n_head
                for i in range(self.args.n_head):
                    cluster_loss_head[i] = np.mean(cluster_loss_for_test[i])

        return cluster_loss_head, loss_record


    def main(self):
        if self.args.only_test:
            # test process
            if self.args.checkpoint_path:
                self.args.checkpoint_path = os.path.join(self.args.checkpoint_path, 'checkpoints/model.pt')
                if os.path.exists(self.args.checkpoint_path):
                    checkpoint = torch.load(self.args.checkpoint_path)
                    classifier_dim_list = []
                    for head_i in range(self.args.n_head):
                        classifier_dim_list.append(checkpoint['model']['1.last_layer.{}.weight_v'.format(head_i)].shape[0])
                    self.maco_init(classifier_dim_list=classifier_dim_list)
                    self.model.load_state_dict(checkpoint['model'], strict=False)
                    self.args.logger.info("model loaded from {}, epoch {}, base_cls:{}.".format(self.args.checkpoint_path, checkpoint['epoch'], checkpoint['base_category']))
                else:
                    raise ValueError('The checkpoint path does not exist.')
                self.test(epoch=checkpoint['epoch'], save_name='Unlabeled image prediction', loss_list=checkpoint['loss_list'], test_type=True)
        else:
            # train process
            self.maco_init()
            params_groups = get_params_groups(self.model)
            optimizer = SGD(params_groups, lr=self.args.lr, momentum=self.args.momentum, weight_decay=self.args.weight_decay)
            exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=50,
                    eta_min=self.args.lr * 1e-3,
                )
            cluster_criterion = DistillLoss(
                                warmup_teacher_temp_epochs=self.args.warmup_teacher_temp_epochs,
                                nepochs=self.args.epochs,
                                ncrops=self.args.n_views,
                                warmup_teacher_temp=self.args.warmup_teacher_temp,
                                teacher_temp=self.args.teacher_temp,
                                num_labeled_classes=self.args.num_labeled_classes,
                                num_unlabeled_classes=self.args.num_unlabeled_classes,
                                student_temp=0.1,
                                repeat_times=self.args.repeat_times,
                            )

            for epoch in range(self.args.epochs):
                # Estimate the unlabeled class number
                if self.args.unknown_tag and epoch == 10:
                    print('estimate unlabeled class number...')
                    DEViT, projector = self.model
                    projector.estimate_novel_number()
                    self.model = nn.ModuleList([DEViT, projector]).to(self.device)
                    params_groups = get_params_groups(self.model)
                    optimizer = SGD(params_groups, lr=optimizer.state_dict()['param_groups'][0]['lr'], momentum=self.args.momentum, weight_decay=self.args.weight_decay)
                # Model training
                cluster_loss_head, loss_record = self.train(epoch, optimizer, cluster_criterion)
                self.args.logger.info('Train Epoch: {} Avg Loss: {:.4f} '.format(epoch, loss_record.avg))
                # Step schedule
                exp_lr_scheduler.step()

                if epoch + 1 == self.args.epochs:
                    # Testing the results after training
                    self.args.logger.info('Predicting for Unlabeled-Image Classification...')
                    self.test(epoch=epoch, save_name='Unlabeled-image prediction', loss_list=cluster_loss_head)
                    # Save the model
                    save_dict = {
                        'model': self.model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': epoch + 1,
                        'loss_list': cluster_loss_head,
                        'base_category': self.args.base_category,
                        'category': self.args.category,
                    }
                    torch.save(save_dict, self.args.model_path)
                    self.args.logger.info("model saved to {}_epoch{}, base_cls:{}.".format(self.args.model_path, epoch, self.args.num_labeled_classes))
