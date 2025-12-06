import torch
import pytorch_lightning as pl
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
import torchmetrics
import torchvision
import torchvision.models as models
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.dataset import Dataset
from torchmetrics.classification import BinaryF1Score
from pytorch_lightning import LightningModule

from transformers import AutoModel

import cv2
import optuna
import warnings
import numpy as np
from PIL import Image
import shutil
import argparse
import re
import pandas as pd
from os.path import isfile, join
from os import listdir


writer = SummaryWriter()

train_sampler = None
class_weights_tensor = None
val_sampler = None
class_weights_tensor_val = None

class CSV_Dataset(Dataset):
    def __init__(self, test_list, test, inception, csv_data_path, csv_file_df, img_path,
                 col_name, label_name, img_size, crop_perc, aug_cfg=None, use_dino=False):
        self.test_indicator = test
        self.csv_data_path = csv_data_path
        self.img_path = img_path
        self.inception = inception
        self.csv_file_df = csv_file_df
        self.col_name = col_name
        self.label_name = label_name
        self.img_size = img_size
        self.crop_perc = crop_perc
        self.use_dino = use_dino

        default_aug = dict(
            RandomEqualize=False, RandomRotation=False, RandomErasing=False, RandomPerspective=False,
            RandomAffine=False, RandomVerticalFlip=False, RandomHorizontalFlip=False, RandomInvert=False,
            ColorJitter=False, ElasticTransform=False, RandomAutocontrast=False, RandomGrayscale=False
        )
        self.aug = {**default_aug, **(aug_cfg or {})}

        compare_dir_csv(self, csv_data_path, img_path)
        if self.col_name in self.csv_file_df.columns:
            self.csv_file_df[self.col_name] = self.csv_file_df[self.col_name].astype(str)

    def __len__(self):
        return self.csv_file_df.shape[0]

    def get_label(self, idx):
        label = 0
        if 'lineage' in self.col_name:
            if self.label_name in self.csv_file_df[self.col_name].iloc[idx]:
                label = 1
        else:
            if self.csv_file_df[self.col_name].iloc[idx] == self.label_name:
                label = 1
        return label

    def __getitem__(self, idx):
        
        if 'file_name' not in self.csv_file_df.columns:
            raise ValueError(f"'file_name' column not found in dataset. Available columns: {list(self.csv_file_df.columns)}")
        
        img_path = self.img_path + self.csv_file_df.file_name.iloc[idx]

        class_id = torch.tensor(self.get_label(idx), dtype=torch.long)

        img = cv2.imread(img_path)
        img = Image.fromarray(img)

        x = self.csv_file_df.point_x.iloc[idx]
        y = self.csv_file_df.point_y.iloc[idx]
        x_img, y_img = img.size
        loc_img_size = self.img_size
        if self.crop_perc != 0:
            loc_img_size = int((x_img + y_img) / 2 * (self.crop_perc + 0.02))
        x = x_img * x
        y = y_img * y

        x0, x1, y0, y1 = get_crop_points(self, x, y, img, loc_img_size)
        cropped_img = img.crop((x0, y0, x1, y1))
        x_crop_size, y_crop_size = cropped_img.size

        if self.use_dino:
            if self.test_indicator:
                dino_transforms = transforms.Compose([
                    transforms.CenterCrop([int(y_crop_size * 0.9), int(x_crop_size * 0.9)]),
                    transforms.Resize((224, 224)),  # DINOv3 uses 224x224
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
            else:
                T = []
                if self.aug['RandomEqualize']:     T.append(transforms.RandomEqualize(p=0.1))
                T.append(transforms.ToTensor())
                if self.aug['RandomRotation']:     T.append(transforms.RandomRotation(degrees=(-20, 20)))
                if self.aug['RandomErasing']:      T.append(transforms.RandomErasing(p=0.1))
                if self.aug['RandomPerspective']:  T.append(transforms.RandomPerspective(p=0.1, distortion_scale=0.3))
                if self.aug['RandomAffine']:       T.append(transforms.RandomAffine(degrees=(-20, 20), translate=(0.1, 0.15), scale=(0.9, 1.2)))
                if self.aug['RandomVerticalFlip']: T.append(transforms.RandomVerticalFlip(p=0.1))
                if self.aug['RandomHorizontalFlip']: T.append(transforms.RandomHorizontalFlip(p=0.1))
                if self.aug['RandomInvert']:       T.append(transforms.RandomInvert(p=0.1))
                if self.aug['ColorJitter']:        T.append(transforms.ColorJitter(brightness=0.2, hue=0.0, saturation=0.2, contrast=0.2))
                if self.aug['ElasticTransform']:   T.append(transforms.ElasticTransform(alpha=120.0))
                if self.aug['RandomAutocontrast']: T.append(transforms.RandomAutocontrast(p=0.1))
                if self.aug['RandomGrayscale']:    T.append(transforms.RandomGrayscale(p=0.1))
                T.append(transforms.CenterCrop([int(y_crop_size * 0.9), int(x_crop_size * 0.9)]))
                T.append(transforms.Resize((224, 224)))
                T.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
                dino_transforms = transforms.Compose(T)
            
            img_tensor = dino_transforms(cropped_img)
        else:
            if self.test_indicator:
                train_transforms = transforms.Compose([
                    transforms.CenterCrop([int(y_crop_size * 0.9), int(x_crop_size * 0.9)]),
                    transforms.Resize((299, 299)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
            else:
                T = []
                if self.aug['RandomEqualize']:     T.append(transforms.RandomEqualize(p=0.1))
                T.append(transforms.ToTensor())
                if self.aug['RandomRotation']:     T.append(transforms.RandomRotation(degrees=(-20, 20)))
                if self.aug['RandomErasing']:      T.append(transforms.RandomErasing(p=0.1))
                if self.aug['RandomPerspective']:  T.append(transforms.RandomPerspective(p=0.1, distortion_scale=0.3))
                if self.aug['RandomAffine']:       T.append(transforms.RandomAffine(degrees=(-20, 20), translate=(0.1, 0.15), scale=(0.9, 1.2)))
                if self.aug['RandomVerticalFlip']: T.append(transforms.RandomVerticalFlip(p=0.1))
                if self.aug['RandomHorizontalFlip']: T.append(transforms.RandomHorizontalFlip(p=0.1))
                if self.aug['RandomInvert']:       T.append(transforms.RandomInvert(p=0.1))
                if self.aug['ColorJitter']:        T.append(transforms.ColorJitter(brightness=0.2, hue=0.0, saturation=0.2, contrast=0.2))
                if self.aug['ElasticTransform']:   T.append(transforms.ElasticTransform(alpha=120.0))
                if self.aug['RandomAutocontrast']: T.append(transforms.RandomAutocontrast(p=0.1))
                if self.aug['RandomGrayscale']:    T.append(transforms.RandomGrayscale(p=0.1))
                T.append(transforms.CenterCrop([int(y_crop_size * 0.9), int(x_crop_size * 0.9)]))
                T.append(transforms.Resize((299, 299)))
                T.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
                train_transforms = transforms.Compose(T)
            
            img_tensor = train_transforms(cropped_img)
        
        return img_tensor, class_id, self.csv_file_df.file_name.iloc[idx]

    
class KelpClassifier(pl.LightningModule):
    def __init__(self, backbone_name, no_filters, LEARNING_RATE ,trainer, trial, img_size, batch_size, acc_val, use_dino=False, model_name=None, hf_token=None): #dropout, learning_rate, 
        super().__init__()
        self.csv_test_results = [[],[],[],[],[],[],[],[]]
        self.img_size = img_size
        self.trainer = trainer
        self.pl_module = LightningModule
        self._trial = trial
        self.batch_size = batch_size
        self.monitor = 'f1_score'
        self.hparams.learning_rate = LEARNING_RATE
        self.accuracy = torchmetrics.Accuracy(task='binary')
        self.backbone_name = backbone_name
        self.acc_val = acc_val
        self.use_dino = use_dino
        self.model_name = model_name
        self.hf_token = hf_token
        
        if self.use_dino:
            self.base_model = AutoModel.from_pretrained(self.model_name, token=self.hf_token)
            hidden_size = self.base_model.config.hidden_size
            self.classifier_head = nn.Linear(hidden_size, 2)
        else:
            backbone = getattr(models, backbone_name)(weights='DEFAULT')

            if self.backbone_name == 'inception_v3': # Initialization for Inception_v3
            #self.model = models.inception_v3(weights='DEFAULT') 
                self.model = backbone
                feature_extract = False
                set_parameter_requires_grad(self.model, feature_extract)
                self.model.aux_logits = False
                self.model.fc = nn.Sequential(
                nn.Linear(self.model.fc.in_features, 2)
                #nn.Linear(10, 2)
                )
            else: # Initialization for all other models
                num_filters = no_filters      
                if num_filters == 0:
                    num_filters = backbone.fc.in_features
                layers = list(backbone.children())[:-1]
                self.feature_extractor = nn.Sequential(*layers)
                num_target_classes = 2
                self.classifier = nn.Linear(num_filters,  num_target_classes)

        self.training_losses = [[],[],[],[],[],[]]
        self.valid_losses = [[],[],[],[],[],[]]
        self.test_losses = [[],[],[],[],[],[]]
        self.test_eck_p = []
        self.roc_curve = [[],[],[],[]]
        #self.save_hyperparameters(ignore=['trainer','trial'])

    def train_dataloader(self):
        # Use num_workers=2 to avoid excessive worker creation on small systems
        global train_sampler
        if train_sampler is not None:
            return DataLoader(training_set, batch_size=self.batch_size, num_workers=30, sampler=train_sampler)
        return DataLoader(training_set, batch_size=self.batch_size, num_workers=30, shuffle=True)
    
    def val_dataloader(self):
        # Use num_workers=2 to avoid excessive worker creation on small systems
        global val_sampler
        if val_sampler is not None:
            return DataLoader(validation_set, batch_size=self.batch_size, num_workers=30, sampler=val_sampler)
        else: 
            val_dataloader = DataLoader(validation_set, batch_size=self.batch_size, num_workers=30, shuffle=False)
            return val_dataloader
    
    def on_validation_end(self):
            epoch = self.current_epoch

            current_score = self.trainer.callback_metrics.get(self.monitor)
            
            if current_score is None:
                message = (
                    "The metric '{}' is not in the evaluation logs for pruning. "
                    "Please make sure you set the correct metric name.".format(self.monitor)
                )
                warnings.warn(message)
                return
            
            self._trial.report(current_score, step=epoch)
            if self._trial.should_prune():
                message = "Trial was pruned at epoch {}.".format(epoch)
                # Remove not successful log
                #!
                shutil.rmtree(self.logger.log_dir, ignore_errors=True)
                raise optuna.TrialPruned(message) #!

    def forward(self, x):
        if self.use_dino:
            # DINOv3: Extract embeddings and pass through classifier head
            # with torch.no_grad():
            base_outputs = self.base_model(pixel_values=x)
            pooler_output = base_outputs.pooler_output  # CLS token embedding
            x = self.classifier_head(pooler_output)
        elif self.backbone_name == 'inception_v3':
            self.model.eval()
            x = self.model(x)
        else:
            self.feature_extractor.eval()
            with torch.no_grad():
                representations = self.feature_extractor(x).flatten(1)
            x = self.classifier(representations)
        return x

    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        metrics, loss, f1_score, top_eck_p,top_class, res_y, prob = analyze_pred(self,x, y, self.acc_val)
        for i, metric in enumerate(metrics):
            self.training_losses[i].append(metric)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y, _ = batch
        metrics, loss, f1_score, top_eck_p, top_class, res_y, prob = analyze_pred(self,x, y, self.acc_val)
        for i, metric in enumerate(metrics):
            self.valid_losses[i].append(metric)
        # only log when not sanity checking
        if not(self.trainer.sanity_checking):
            self.log('f1_score', f1_score, on_step=False, on_epoch=True)
        #return f1_score
        image_to_tb(self, batch, batch_idx, 'train')
    
    def test_step(self, batch, batch_idx):
        x, y, filenames = batch
        metrics, loss, f1_score,top_eck_p, top_class, res_y, prob = analyze_pred(self,x, y, self.acc_val)
        #metrics=[loss.item(), accuracy.item(), TP, TN, FP, FN]
        for i, metric in enumerate(metrics):
            self.test_losses[i].append(metric)
        for single_prob in top_eck_p:
            self.test_eck_p.append(single_prob)
        accuracy, precision, recall, f1_score = get_acc_prec_rec_f1(self, metric = self.test_losses)
        image_to_tb(self, batch, batch_idx, 'test')
        
        global path_label
        
        probs = prob.cpu().numpy()
        truths = y.cpu().numpy()
        preds = top_class.cpu().numpy()
        
        batch_results = []
        for i in range(len(filenames)):
            batch_results.append([probs[i][0], probs[i][1], truths[i], preds[i], filenames[i]])
            
        self.csv_test_results[path_label].extend(batch_results)

    
    def on_train_epoch_end(self):
        
        name = 'train'
        metric = ['loss', 'accuracy', 'precision', 'recall', 'f1_score']
        accuracy, precision, recall, f1_score = get_acc_prec_rec_f1(self, metric = self.training_losses)
        loss = np.mean(self.training_losses[0])

        metric_list = [loss, accuracy,  precision, recall, f1_score]
        for i, var in enumerate(metric):
            log_to_graph(self, metric_list[i], var, name, self.global_step)
        self.training_losses = [[],[],[],[],[],[]]  # reset for next epoch

    def on_validation_epoch_end(self):
        #value, var, name
        name = 'valid'
        metric = ['loss', 'accuracy', 'precision', 'recall', 'f1_score']
        accuracy, precision, recall, f1_score = get_acc_prec_rec_f1(self, metric = self.valid_losses)
        loss = np.mean(self.valid_losses[0])

        metric_list = [loss, accuracy, precision, recall, f1_score]
        if not(self.trainer.sanity_checking):
            for i, var in enumerate(metric):
                log_to_graph(self, metric_list[i], var, name, self.global_step)
        self.valid_losses = [[],[],[],[],[],[]]  

    def on_test_epoch_start(self):
        self.roc_curve = [[],[],[],[]]

    def on_test_epoch_end(self):
        name = 'test'
        metric = ['loss', 'accuracy', 'precision', 'recall', 'f1_score']
        accuracy, precision, recall, f1_score = get_acc_prec_rec_f1(self, metric = self.test_losses)
        loss = np.mean(self.test_losses[0])
        test_pred_hist = get_pred_histogram(self, self.test_eck_p)
        metric_list = [loss, accuracy, precision, recall, f1_score]
        global path_label
        for i, var in enumerate(metric):
            if not(real_test): #for normal testing
                log_to_graph(self, metric_list[i], var, name, self.global_step)
            else: 
                self.logger.experiment.add_scalars('test_'+var, {name: metric_list[i]},path_label)
        
        # Add probability histogramm to log
        if real_test: prob_name = name+'/'+str(path_label)
        else: prob_name = name
        
        for j, value in enumerate(test_pred_hist):
            step = 5 + j
            log_to_graph(self, value, 'test_probability', prob_name, step)
        self.test_losses = [[],[],[],[],[],[]]  # reset for next epoch
        self.test_eck_p = [] # reset for next epoch
        
        save_test_csv(self)
    
    def predict_step(self, batch, batch_idx): 
        # This can be used for implementation
        x, y, filenames = batch
        y_hat = self(x)
        #loss = F.cross_entropy(y_hat, y)
        prob = F.softmax(y_hat, dim=1)
        top_p, top_class = prob.topk(1, dim = 1)

        return batch_idx, int(y[0]), int(top_class.data[0][0]), float(top_p.data[0][0])

    def configure_optimizers(self):
        if self.use_dino:
            # DINOv3: Include both base model and classifier head parameters
            params = list(self.base_model.parameters()) + list(self.classifier_head.parameters())
            return getattr(torch.optim, optimizer_name)(params, weight_decay=l2_param, lr=self.hparams.learning_rate)
        else:
            return getattr(torch.optim, optimizer_name)(self.parameters(), weight_decay=l2_param, lr=self.hparams.learning_rate)

def save_test_csv(self):
    global path_label
    
    path_list = [
    'WA', 
    'NSW_Broughton', 
    'VIC_Prom',
    'VIC_Discoverybay', 
    'TAS_Lanterns',
    'Port_Phillip_Heads',
    'Jervis_Bay',
    'Gulf_St_Vincent'
    ]
    
    if crop_perc != 0:
        dir = logger_path+log_name+'/perc_'+str(int(crop_perc*100))+'/' 
    else: 
        dir = logger_path+log_name+'/'+str(img_size)+'/'

    test_csv_path = dir + 'lightning_logs/version_{}/'.format(self.trainer.logger.version) + 'test_results_'+ path_list[path_label]+'.csv'

    df = pd.DataFrame(self.csv_test_results[path_label], columns=('Others', 'Ecklonia', 'Truth', 'Pred', 'Filename')) 
    
    # saving the dataframe 
    #df.to_csv(logger_path + log_name +'/'+ str(img_size)+'/lightnings_logs/test_results_'+ path_list[path_label]+'.csv')
    df.to_csv(test_csv_path)
    

def get_crop_points(self, x, y, original_image, img_size):

    x_img, y_img = original_image.size
    crop_dist = img_size/2 
    if x - crop_dist < 0: x0 = 0
    else: x0 = x - crop_dist

    if y - crop_dist < 0: y0 = 0
    else: y0 = y - crop_dist

    if x + crop_dist > x_img: x1 = x_img
    else: x1 = x + crop_dist

    if y + crop_dist > y_img: y1 = y_img
    else: y1 = y + crop_dist

    return  int(x0), int(x1), int(y0), int(y1)

def compare_dir_csv(self, csv_path, img_path):
    # Suppress Warning
    pd.set_option('mode.chained_assignment', None)

    if self.csv_file_df.empty:
        print(f"Warning: Empty DataFrame passed to compare_dir_csv for {img_path}")
        self.csv_file_df['file_name'] = pd.Series(dtype=str)  # Create empty column
        return


    self.csv_file_df.columns = self.csv_file_df.columns.astype(str).str.replace('[.]', '_', regex=True)

    # Check if required columns exist
    if 'point_media_path_best' not in self.csv_file_df.columns:
        print(f"Warning: 'point_media_path_best' column not found in DataFrame. Available columns: {list(self.csv_file_df.columns)}")
        self.csv_file_df['file_name'] = pd.Series(dtype=str)  # Create empty column
        return

    # Normalize the media path column to string then extract the basename (without extension)
    self.csv_file_df['file_name'] = (
        self.csv_file_df.point_media_path_best.astype(str)
        .str.replace(r'(?i)(.*)\.jpg\.?', '\\1', regex=True)
        .astype('str')
    )

    # delete everything before the last '/' in the web address (operate on string)
    self.csv_file_df.file_name = self.csv_file_df.file_name.astype(str).str.replace(r'.*/(.*)', '\\1', regex=True).astype('str')
    # replace all irregular characters with '_' in the web address
    self.csv_file_df.file_name = self.csv_file_df.file_name.astype(str).str.replace(r"\W", "_", regex=True).astype('str')
    # Add campaign key and .jpg to filename (ensure campaign key is string first)
    self.csv_file_df.file_name = (
        self.csv_file_df.point_media_deployment_campaign_key.astype(str)
        .str.replace(r"\W", "_", regex=True)
        .astype('str') + '-' + self.csv_file_df.file_name + '.jpg'
    )
    
    # Get all files that are in dir
    onlyfiles = [f for f in listdir(img_path) if isfile(join(img_path, f))]
    dir_list_df = pd.Series(onlyfiles)
    # Check which files are actually in the dir
    self.csv_file_df["exists"] = self.csv_file_df.file_name.isin(dir_list_df)

    # Report counts both for all entries (multiple points per image) and unique images
    print("Amount of dataset entries with existing/missing images (includes duplicate points):")
    print(self.csv_file_df.exists.value_counts())

    unique_files_df = self.csv_file_df.drop_duplicates(subset="file_name")
    print("Amount of unique image files found/missing:")
    print(unique_files_df.exists.value_counts())
    # Delete all entries that are not downloaded from CSV file
    self.csv_file_df = self.csv_file_df[self.csv_file_df.exists]

def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

def get_pred_histogram(self, test_eck_p):
    test_pred_hist = [0]*5
    for entry in test_eck_p:
        if (entry.item() >0.5 and entry.item()<=0.6): test_pred_hist[0] += 1
        elif (entry.item() >0.6 and entry.item()<=0.7): test_pred_hist[1] += 1
        elif (entry.item() >0.7 and entry.item()<=0.8): test_pred_hist[2] += 1
        elif (entry.item() >0.8 and entry.item()<=0.9): test_pred_hist[3] += 1
        elif entry.item() >0.9: test_pred_hist[4] += 1
    return test_pred_hist

def get_acc_prec_rec_f1(self, metric):
    TP = np.sum(metric[2]) 
    TN = np.sum(metric[3]) 
    FP = np.sum(metric[4]) 
    FN = np.sum(metric[5])
    
    precision = 0
    recall = 0
    f1_score = 0
    accuracy = 0
    if TP + TN > 0:
        accuracy = (TP + TN)/(TP+FP+TN+FN)
    if TP > 0: 
        precision = TP/(TP+FP)
        recall = TP / (TP + FN)
        f1_score = 2*(precision*recall)/(precision+recall)
    return accuracy, precision, recall, f1_score

def analyze_pred(self,x,y, acc_val):
        y_hat = self(x)
        prob = F.softmax(y_hat, dim=1)
        global class_weights_tensor
        weight = None
        if class_weights_tensor is not None:
            weight = class_weights_tensor.to(y_hat.device)
        if weight is not None:
            loss = F.cross_entropy(y_hat, y, weight=weight)
        else:
            loss = F.cross_entropy(y_hat, y)
        top_p, top_class = prob.topk(1, dim = 1)
        # Threshold
        global threshold
        top_og = top_p.detach().clone()

        #for idx, value in enumerate(top_p):
        #    if value < threshold: top_p[idx] = 0

        top_eck_p = top_p * top_class
        top_class = torch.reshape(top_class, (-1,))
        accuracy = self.accuracy(top_class, y)
        TP=0
        TN=0
        FP=0
        FN=0
        for i in range(len(top_class)):    
            if top_class[i] == 1:
                if top_class[i] == y[i]: 
                    TP +=1
                    self.roc_curve[0].append(top_og[i].item())
                else: 
                    FP += 1
                    self.roc_curve[2].append(top_og[i].item())
            elif top_class[i] == 0: 
                if top_class[i] == y[i]: 
                    TN += 1
                    self.roc_curve[1].append(top_og[i].item())
                else: 
                    FN += 1
                    self.roc_curve[3].append(top_og[i].item())
            else: print('Error with prediction')
        if acc_val == "gpu":
            f1_metric = BinaryF1Score().to('cuda')
        else:
            f1_metric = BinaryF1Score()
        f1_score = f1_metric(top_class, y)
        #prec_metric = BinaryPrecision().to('cuda')
        #prec_score = prec_metric(top_class, y)
        #rec_metric = BinaryRecall().to('cuda')
        #rec_score = rec_metric(top_class, y)
        #metrics=[loss.item(), accuracy.item(), f1_score.item(), prec_score.item(), rec_score.item()]
        metrics=[loss.item(), accuracy.item(), TP, TN, FP, FN]
        return metrics, loss, f1_score, top_eck_p, top_class, y, prob

def get_args():
    parser = argparse.ArgumentParser(description='Enter Parameters to define model training.')

    parser.add_argument('--percent_valid_examples', metavar='pve', type=float, help='The percentage of valid examples taking out of dataset', default=0.1)

    parser.add_argument('--percent_test_examples', metavar='pte', type=float, help='The percentage of test examples taking out of dataset', default=0.1)

    parser.add_argument('--limit_train_batches', metavar='ltrb', type=float, help='Limits the amount of entries in the trainer for debugging purposes', default=1.0) #!

    parser.add_argument('--limit_val_batches', metavar='lvb', type=float, help='Limits the amount of entries in the trainer for debugging purposes', default=1.0) #!

    parser.add_argument('--limit_test_batches', metavar='lteb', type=float, help='Limits the amount of entries in the trainer for debugging purposes', default=1.0) #!

    parser.add_argument('--epochs', metavar='epochs', type=int, help='The number of epochs the algorithm trains', default=1) #!

    parser.add_argument('--log_path', metavar='log_path', type=str, help='The path where the logger files are saved', default='./Logs/')

    parser.add_argument('--log_name', metavar='log_name', type=str, help='Name of the experiment.', default='unnamed')

    parser.add_argument('--img_path', metavar='img_path', type=str, help='Path to the database of images', default='./Images/') #/pvol/Seagrass_Database/

    parser.add_argument('--csv_path', metavar='csv_path', type=str, help='Path to the csv file describing the images', default='./Annotationsets/29219_neighbour_Sand _ mud (_2mm).csv')
    #/pvol/Final_Eck_1_to_10_Database/Original_images/22754_neighbour_Seagrass_cover_NMSC_list.csv
    #/pvol/Final_Eck_1_to_10_Database/Original_images/205282_neighbour_Hard_coral_cover_NMSC_list.csv
    #/pvol/Final_Eck_1_to_10_Database/Original_images/405405_neighbour_Macroalgal_canopy_cover_NMSC_list.csv
    #/pvol/Final_Eck_1_to_10_Database/Original_images/164161_1_to_1_neighbour_Ecklonia_radiata_except.csv
    #/pvol/Final_Eck_1_to_1_neighbour_Database/Original_images/164161_1_to_1_neighbour_Ecklonia_radiata_except.csv

    parser.add_argument('--n_trials', metavar='n_trials', type=int, help='Number of trials that Optuna runs for', default=1) #!

    parser.add_argument('--backbone', metavar='backbone', type=str, help='Name of the model which should be used for transfer learning', default='inception_v3')

    parser.add_argument('--real_test',  help='If True: a seperate dataset is used, if False dataset is extracted out of training set. ', action='store_false') #!

    parser.add_argument('--test_img_path', metavar='test_img_path', type=str, help='Path to the database of test images', default='/pvol/Ecklonia_Testbase/NSW_Broughton/')

    parser.add_argument('--img_size', metavar='img_size', type=int, help='Defines the size of the used image.', default=299)
    
    parser.add_argument('--crop_perc', metavar='crop_perc', type=float, help= 'Defines percentage that is used to crop the image.', default=0.16)

    parser.add_argument('--batch_size', metavar='batch_size', type=int, help= 'Defines batch_size that is used to train algorithm.', default=192) #!

    parser.add_argument('--label_name', metavar='label_name', type=str, help='Name of the label used in the csv file', default='Physical > Substrate > Unconsolidated (soft) > Sand / mud (<2mm)') #Seagrass cover
    #Macroalgal canopy cover

    parser.add_argument('--cross_validation', metavar='cross_validation', type=int, help= 'Defines how many sets the dataset is going to be divided in for cross validation.', default=0) #!
    
    # parser.add_argument('--col_name', metavar='col_name', type=str, help='Name of the column that should be used for filtering e.g. "label_name", "translated_label_name", "lineage_name"', default='label_translated_lineage_names') 
    parser.add_argument('--col_name', metavar='col_name', type=str, help='Name of the column that should be used for filtering e.g. "label_name", "translated_label_name", "lineage_name"', default='label_translated_lineage_names') 
    
    parser.add_argument('--grid_search',  help='If True: a grid search from 1 to 99 percent in 5 percent increment.', action='store_true') #!

    parser.add_argument('--use_dino', help='If True: use DINOv3 instead of Inception/other models', action='store_true') #!
    
    parser.add_argument('--dino_model_name', metavar='dino_model_name', type=str, help='HuggingFace model identifier for DINOv3', default='facebook/dinov3-vit7b16-pretrain-lvd1689m')

    parser.add_argument('--hf_token', metavar='hf_token', type=str, help='HuggingFace API token for accessing private models or gated models. Can also be set via HF_TOKEN environment variable', default=None)

    args =parser.parse_args()
    no_filters = 0
    return args.percent_valid_examples,args.percent_test_examples,args.limit_train_batches,args.limit_val_batches,args.limit_test_batches,args.epochs,args.log_path,args.log_name,args.img_path, args.n_trials,args.backbone, no_filters, args.real_test, args.test_img_path, args.img_size, args.csv_path, args.crop_perc, args.batch_size, args.label_name, args.cross_validation, args.col_name, args.grid_search, args.use_dino, args.dino_model_name, args.hf_token

def log_to_graph(self, value, var, name ,global_step):
    self.logger.experiment.add_scalars(var, {name: value},global_step)

def image_to_tb(self, batch, batch_idx, step_name):
    global path_label
    tensorboard = self.logger.experiment
    should_log = False
    if step_name == 'train':
        should_log = (batch_idx % 200 == 0)
    else:
        should_log = (batch_idx % 200 == 0)

    if not should_log:
        return batch_idx

    others_batch_images = []
    ecklonia_batch_images = []
    for index, image in enumerate(batch[0]):
        image = transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225])(image)
        if batch[1][index] == 0:
            others_batch_images.append(image)
        else:
            ecklonia_batch_images.append(image)

    if step_name == 'test':
        others_grid = torchvision.utils.make_grid(others_batch_images)
        tensorboard.add_image('Other images ' + step_name, others_grid, path_label)
        try:
            ecklonia_grid = torchvision.utils.make_grid(ecklonia_batch_images)
            tensorboard.add_image(one_word_label + ' images ' + step_name, ecklonia_grid, path_label)
        except:
            print('No ' + one_word_label + ' entries to post to Tensorboard.')
    else:
        others_grid = torchvision.utils.make_grid(others_batch_images)
        tensorboard.add_image('Other images ' + step_name, others_grid, batch_idx)
        try:
            ecklonia_grid = torchvision.utils.make_grid(ecklonia_batch_images)
            tensorboard.add_image(one_word_label + ' images ' + step_name, ecklonia_grid, batch_idx)
        except:
            print('No ' + one_word_label + ' entries to post to Tensorboard.')
    return batch_idx

def display_dataloader(data_loader, name, col_name, label_name):
    counter = [0, 0]
    for idx in data_loader.dataset.indices:
        if 'lineage' in col_name:
            if label_name in data_loader.dataset.dataset.csv_file_df[col_name].iloc[idx]:
                counter[1] += 1
            else:
                counter[0] += 1
        else:
            if data_loader.dataset.dataset.csv_file_df[col_name].iloc[idx] == label_name:
                counter[1] += 1
            else:
                counter[0] += 1
    print('The {} comprises of: {} {} & Others {} \n'.format(name, label_name, counter[1], counter[0]))

def get_test_sets(csv_file_df, col_name, label_name):
    result = csv_file_df.groupby('point_media_deployment_campaign_key').agg(
        total_entries=pd.NamedAgg(column=col_name, aggfunc='size'),
        matching_entries=pd.NamedAgg(column=col_name,
                                     aggfunc=lambda x: (x == label_name).sum())
    )
    result['ratio'] = result['matching_entries'] / result['total_entries']
    filtered_result = result[(result['ratio'] > 0.2) & (result['total_entries'] >= 1000)]
    sorted_result = filtered_result.sort_values(by='total_entries')
    campaigns_to_extract = sorted_result.head(3).index.tolist()
    
    df1, df2, df3 = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if len(campaigns_to_extract) > 0:
        df1 = csv_file_df[csv_file_df['point_media_deployment_campaign_key'] == campaigns_to_extract[0]]
        print(f"Length of first test dataset: {len(df1)}")
    if len(campaigns_to_extract) > 1:
        df2 = csv_file_df[csv_file_df['point_media_deployment_campaign_key'] == campaigns_to_extract[1]]
        print(f"Length of second test dataset: {len(df2)}")
    if len(campaigns_to_extract) > 2:
        df3 = csv_file_df[csv_file_df['point_media_deployment_campaign_key'] == campaigns_to_extract[2]]
        print(f"Length of third test dataset: {len(df3)}")
    csv_file_df = csv_file_df[~csv_file_df['point_media_deployment_campaign_key'].isin(campaigns_to_extract)]
    return df1, df2, df3, csv_file_df



def objective(trial: optuna.trial.Trial) -> float:

    ###############
    # Optuna Params
    ###############
    global RandomEqualize, RandomRotation, RandomErasing, RandomPerspective, RandomAffine, RandomVerticalFlip, RandomHorizontalFlip, RandomInvert, ColorJitter, ElasticTransform, RandomAutocontrast, RandomGrayscale, hf_token, img_size, crop_perc

    RandomEqualize, RandomRotation, RandomVerticalFlip, RandomHorizontalFlip  = True, True, True, True
    
    RandomInvert, RandomAutocontrast, RandomErasing, RandomPerspective, RandomAffine, ColorJitter, ElasticTransform, RandomGrayscale = False, False, False, False, False, False, False, False
    
    LEARNING_RATE = 1e-5

    global threshold
    threshold = 0.5

    ##############
    # Data Loading
    ##############
    inception = False
    if backbone_name == 'inception_v3': 
        inception = True

    test_list = []

    csv_file_df = pd.read_csv(csv_path, on_bad_lines='skip', low_memory=False)

    # pass parameters instead of globals
    test_df1, test_df2, test_df3, train_val_df = get_test_sets(csv_file_df, col_name, label_name)

    train_val_set = CSV_Dataset(
        test_list, test=False, inception=inception,
        csv_data_path=csv_path, csv_file_df=train_val_df, img_path=img_path,
        col_name=col_name, label_name=label_name, img_size=img_size, crop_perc=crop_perc,
        use_dino=use_dino
    )

    global training_set, validation_set
    training_set, validation_set = torch.utils.data.random_split(
        train_val_set, [0.80, 0.20], generator=torch.Generator().manual_seed(4234)
    )
    # Debug: Print dataset sizes
    print(f"\n{'='*60}")
    print(f"Dataset sizes:")
    print(f"  Total: {len(train_val_set)}")
    print(f"  Training: {len(training_set)}")
    print(f"  Validation: {len(validation_set)}")
    print(f"  Batch size: {batch_size}")

    global train_sampler, val_sampler, class_weights_tensor, class_weights_tensor_val
    train_sampler = None
    val_sampler = None
    class_weights_tensor_val = None
    class_weights_tensor = None

    # # Compute class weights based on the training subset
    # pos_count = 0
    # neg_count = 0
    # label_buffer = []
    # for original_idx in training_set.indices:
    #     label = training_set.dataset.get_label(original_idx)
    #     if label == 1:
    #         pos_count += 1
    #     else:
    #         neg_count += 1
    #     label_buffer.append(label)

    # if pos_count > 0 and neg_count > 0:
    #     pos_weight = neg_count / pos_count
    #     class_weights_tensor = torch.tensor([1.0, pos_weight], dtype=torch.float32)
    #     weighted_samples = [pos_weight if label == 1 else 1.0 for label in label_buffer]
    #     sample_tensor = torch.tensor(weighted_samples, dtype=torch.double)
    #     train_sampler = WeightedRandomSampler(sample_tensor, num_samples=len(sample_tensor), replacement=True)
    #     print(f"Using class weights [neg=1.0, pos={pos_weight:.2f}] with weighted random sampler.")
    # else:
    #     print("Warning: Unable to compute class weights (no positive or negative samples in training split).")
    # pos_count_val = 0
    # neg_count_val = 0
    # label_buffer_val = []
    # for val_idx in validation_set.indices:
    #     labels_val = validation_set.dataset.get_label(val_idx)
    #     if labels_val == 1:
    #         pos_count_val += 1
    #     else:
    #         neg_count_val += 1
    #     label_buffer_val.append(labels_val)
    
    # if pos_count_val > 0 and neg_count_val > 0:
    #     pos_weight_val = neg_count_val / pos_count_val
    #     class_weights_tensor_val = torch.tensor([1.0, pos_weight_val], dtype=torch.float32)
    #     weighted_samples_val = [pos_weight_val if label == 1 else 1.0 for label in label_buffer_val]
    #     sample_tensor_val = torch.tensor(weighted_samples_val, dtype=torch.double)
    #     val_sampler = WeightedRandomSampler(sample_tensor_val, num_samples=len(sample_tensor_val), replacement=True)
    #     print(f"Using validation class weights [neg=1.0, pos={pos_weight_val:.2f}] with weighted random sampler.")
    # else:
    #     print("Warning: Unable to compute validation class weights (no positive or negative samples in validation split).")
    if cross_validation != 0:
        train_index = [0,1,2,3,4]
        train_index.remove(cross_counter)
        cross_sets = []*cross_validation
        cross_sets = torch.utils.data.random_split(train_val_set,[0.2,0.2,0.2,0.2,0.2], generator=torch.Generator().manual_seed(4234))
        validation_set = cross_sets[cross_counter]

        training_set = torch.utils.data.ConcatDataset([cross_sets[train_index[0]],cross_sets[train_index[1]], cross_sets[train_index[2]], cross_sets[train_index[3]] ])

    acc_val = 'cpu'
    if torch.cuda.is_available(): acc_val = 'gpu'
    
    if crop_perc != 0:
        dir = logger_path+log_name+'/perc_'+str(int(crop_perc*100))+'/' 
    else: 
        dir = logger_path+log_name+'/'+str(img_size)+'/'

    trainer = pl.Trainer(
        logger=True,
        default_root_dir=dir,
        enable_checkpointing=True,
        max_epochs=epochs,
        accelerator=acc_val,
        #callbacks=[EarlyStopping(monitor="f1_score", mode="max")],
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        limit_test_batches=limit_test_batches,
        precision=16,
        log_every_n_steps=50,
        #auto_scale_batch_size="binsearch",
        #auto_lr_find=False, #!
    )
    
    model = KelpClassifier(backbone_name, 
                            no_filters, 
                            LEARNING_RATE, 
                            batch_size = batch_size, 
                            trial = trial, 
                            #monitor ='f1_score', 
                            trainer= trainer,  
                            #pl_module = LightningModule, 
                            img_size=img_size,
                            acc_val=acc_val,
                            use_dino=use_dino,
                            model_name=dino_model_name if use_dino else None,
                            hf_token=hf_token if use_dino else None)
    #trainer.tune(model)
    trainer.fit(model)
    

    ##########
    # Logger #
    ##########
    hyperparameters = dict(
            optimizer_name = optimizer_name,
            learning_rate=LEARNING_RATE,#model.hparams.learning_rate,  
            backbone = backbone_name,
            #batchsize = model.batch_size, 
            threshold = threshold,
            f1_score = trainer.callback_metrics["f1_score"].item(),
            RandomEqualize=RandomEqualize, 
            RandomRotation=RandomRotation, 
            RandomErasing=RandomErasing, 
            RandomPerspective=RandomPerspective, 
            RandomAffine=RandomAffine, 
            RandomVerticalFlip=RandomVerticalFlip, 
            RandomHorizontalFlip=RandomHorizontalFlip, 
            RandomInvert=RandomInvert, 
            ColorJitter=ColorJitter, 
            ElasticTransform=ElasticTransform, 
            RandomAutocontrast=RandomAutocontrast, RandomGrayscale=RandomGrayscale
            )
    if use_dino:
        hyperparameters['dino_model'] = dino_model_name
    if crop_perc != 0:
        hyperparameters['crop_perc']=crop_perc
    else:
        hyperparameters['image_size']= img_size 
    if not(real_test):
        hyperparameters['test_perc'] = percent_test_examples 


    trainer.logger.log_hyperparams(hyperparameters)

    
    # Handle pruning based on the intermediate value.
    if trial.should_prune(): #!
        raise optuna.TrialPruned()
    
    # value copied here so that it is not influenced by different testing options
    f1_score_end = trainer.callback_metrics["f1_score"].item()

    #Used for Ecklonia
    path_list = [
        '/pvol/Ecklonia_Testbase/WA/Original_images/annotations-u45-leo_kelp_SWC_WA_AI_test-leo_kelp_AI_SWC_WA_test_25pts-8148-7652a9b48f0e3186fe5d-dataframe.csv', 
        '/pvol/Ecklonia_Testbase/NSW_Broughton/Original_images/annotations-u45-leo_kelp_AI_test_broughton_is_NSW-leo_kelp_AI_test_broughton_is_25pts-8152-7652a9b48f0e3186fe5d-dataframe.csv', 
        '/pvol/Ecklonia_Testbase/VIC_Prom/Original_images/annotations-u45-leo_kelp_AI_test_prom_VIC-leo_kelp_AI_test_prom_25pts-8150-7652a9b48f0e3186fe5d-dataframe.csv',
        '/pvol/Ecklonia_Testbase/VIC_Discoverybay/Original_images/annotations-u45-leo_kelp_AI_test_discoverybay_VIC_phylospora-leo_kelp_AI_test_db_phylospora_25pts-8149-7652a9b48f0e3186fe5d-dataframe.csv', 
        '/pvol/Ecklonia_Testbase/TAS_Lanterns/Original_images/annotations-u45-leo_kelp_AI_test_lanterns_TAS-leo_kelp_AI_test_lanterns_25pts-8151-7652a9b48f0e3186fe5d-dataframe.csv', 
        '/pvol/Ecklonia_Testbase/Gulf_St_Vincent/Original_images/Ecklonia_RLS_Gulf St Vincent_2012.csv',
        '/pvol/Ecklonia_Testbase/Jervis_Bay/Original_images/Ecklonia_RLS_Jervis Bay Marine Park_2015.csv',
        '/pvol/Ecklonia_Testbase/Port_Phillip_Heads/Original_images/Ecklonia_RLS_Port Phillip Heads_2010.csv'
        ]
    
    # Used for Hardcoral
    path_list = [
        '/pvol/NMSC_Testbase/Hardcoral_Queensland/Original_images/Hardcoral_RLS_Queensland (other)_2015.csv',
        '/pvol/NMSC_Testbase/Hardcoral_Norfolk/Original_images/Hardcoral_RLS_Norfolk Island_2013.csv',
        '/pvol/NMSC_Testbase/Hardcoral_Ningaloo/Original_images/Hardcoral_RLS_Ningaloo Marine Park_2016.csv'
    ]

    # Used for Macroalgal
    path_list = [
        '/pvol/NMSC_Testbase/Macroalgal_Port_Phillip/Original_images/Macroalgal_RLS_Port Phillip Bay_2017.csv',
        '/pvol/NMSC_Testbase/Macroalgal_Gulf/Original_images/Macroalgal_RLS_Gulf St Vincent_2012.csv',
        '/pvol/NMSC_Testbase/Macroalgal_Jervis/Original_images/Macroalgal_RLS_Jervis Bay Marine Park_2015.csv'
    ]

    # Used for Seagrass
    path_list = [
        '/pvol/NMSC_Testbase/Seagrass_Port_Phillip_2010/Original_images/Seagrass_RLS_Port Phillip Heads_2010.csv',
        '/pvol/NMSC_Testbase/Seagrass_Port_Phillip_2016/Original_images/Seagrass_RLS_Port Phillip Bay_2016.csv',
        '/pvol/NMSC_Testbase/Seagrass_Port_Phillip_2017/Original_images/Seagrass_RLS_Port Phillip Bay_2017.csv'
    ]
    # Testset loading
    test_set = None  # Initialize before loop
    for idx, test_df in enumerate([test_df1, test_df2, test_df3]):
        global path_label
        path_label = idx
        
        # Skip empty test sets
        if test_df.empty:
            print(f"Skipping empty test set {idx}")
            continue
        
        test_set = CSV_Dataset(
            test_list, test=True, inception=inception,
            csv_data_path=csv_path, csv_file_df=test_df, img_path=img_path,
            col_name=col_name, label_name=label_name, img_size=img_size, crop_perc=crop_perc,
            use_dino=use_dino
        )
        
        # Skip if test set is empty after processing
        if len(test_set) == 0:
            print(f"Skipping test set {idx} (no valid images after processing)")
            test_set = None
            continue
        
        test_loader = torch.utils.data.DataLoader(
            test_set, batch_size=batch_size, shuffle=False, num_workers=30
        )
        trainer.test(ckpt_path='best', dataloaders=test_loader)
    
    # Only print total samples if test_set was created
    if test_set is not None:
        print('Number of samples overall: {}'.format(len(train_val_set) + len(test_set)))
    else:
        print('Number of training+validation samples: {}'.format(len(train_val_set)))
    
    # Save the best DINOv3 backbone weights
    if use_dino:
        best_model_path = trainer.checkpoint_callback.best_model_path
        if best_model_path:
            print(f"Extracting backbone from best checkpoint: {best_model_path}")
            try:
                checkpoint = torch.load(best_model_path)
                state_dict = checkpoint['state_dict']
                backbone_state_dict = {}
                for key, value in state_dict.items():
                    if key.startswith('base_model.'):
                        new_key = key[len('base_model.'):]
                        backbone_state_dict[new_key] = value
                
                backbone_save_path = f"{dir}/dino_backbone_best.pth"
                torch.save(backbone_state_dict, backbone_save_path)
                print(f"Saved DINOv3 backbone weights to {backbone_save_path}")
            except Exception as e:
                print(f"Failed to save backbone weights: {e}")

    return f1_score_end

if __name__ == '__main__':
    percent_valid_examples, percent_test_examples, limit_train_batches, limit_val_batches, limit_test_batches, epochs, logger_path, log_name, img_path, n_trials, backbone_name, no_filters, real_test, test_img_path, img_size, csv_path, crop_perc, batch_size, label_name, cross_validation, col_name, grid_search, use_dino, dino_model_name, hf_token = get_args()

    import os
    if hf_token is None:
        hf_token = os.getenv('HF_TOKEN')
    
    if hf_token is not None:
        from huggingface_hub import login
        login(token=hf_token)
        print(f"✓ HuggingFace authentication successful")
    
    one_word_label = label_name.split()[0] #only use first word
    cross_counter = 0
    
    if use_dino:
        print(f"✓ Using DINOv3 model: {dino_model_name}")
        backbone_name = None 
        no_filters = 0
    else:
        backbone_name = 'inception_v3'
        no_filters = 0
        print(f"✓ Using Inception v3 backbone")
    
    optimizer_name = 'AdamW'
    l2_param = 0.01

    
    #for cross_counter in range(cross_validation):
        
        
        # Used for precent test
    #for size in range(12,28,2): #!
    #for size in [1,5,8,10,12,14,15,16,18,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95]:
    #for size in [10,12,14,15,16,18,20,25,30,35,40]:
    
    #crop_perc = size/100
        #if size == 0: size =1
    
    if grid_search == True: 
        for_array = range(1,99,5)
        for_array = [float(num) / 100 for num in for_array]
    elif cross_validation != 0:
        for_array = range(cross_validation)
    else: 
        for_array = [1]

    for i in for_array:
        # If this is a Gridsearch update the crop_perc for each iteration
        if grid_search:
            crop_perc = i
        study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
        study.optimize(objective, n_trials=n_trials, timeout=None)

        print("Number of finished trials: {}".format(len(study.trials)))
        print("Best trial:")
        trial = study.best_trial

        print("  Value: {}".format(trial.value))

        print("  Params: ")
        for key, value in trial.params.items():
            print("    {}: {}".format(key, value))

                #importance_dict = optuna.importance.get_param_importances(study)
                #print(importance_dict)
                        
                    #cli_main()# PyTorch related
