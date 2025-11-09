import logging
import os
import torch


class Config():
    def __init__(self):


        self.project_dir = os.path.dirname(os.path.abspath(__file__))
        self.dataset_dir = os.path.join(self.project_dir, 'data')

        self.train_corpus_file_paths = [os.path.join(self.dataset_dir, 'train.de'),
                                        os.path.join(self.dataset_dir, 'train.en')]
        self.val_corpus_file_paths = [os.path.join(self.dataset_dir, 'val.de'),
                                      os.path.join(self.dataset_dir, 'val.en')]
        self.test_corpus_file_paths = [os.path.join(self.dataset_dir, 'test.de'),
                                       os.path.join(self.dataset_dir, 'test.en')]

        self.min_freq = 1

        # --- 模型超参数  ---
        self.batch_size = 32
        self.d_model = 128
        self.num_head = 4
        self.num_encoder_layers = 2
        self.num_decoder_layers = 2
        self.dim_feedforward = 512
        self.dropout = 0.1

        # --- 训练超参数 ---
        self.beta1 = 0.9
        self.beta2 = 0.98
        self.epsilon = 10e-9
        self.learning_rate = 3e-4
        self.epochs = 10
        self.clip_value = 1.0

        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        self.model_save_dir = os.path.join(self.project_dir, 'cache')
        if not os.path.exists(self.model_save_dir):
            os.makedirs(self.model_save_dir)
        self.vocab_cache_path = os.path.join(self.model_save_dir, "vocab_spacy.pt")
        self.train_data_cache_path = os.path.join(self.model_save_dir, "train_data_spacy.pt")
        self.val_data_cache_path = os.path.join(self.model_save_dir, "val_data_spacy.pt")
        self.test_data_cache_path = os.path.join(self.model_save_dir, "test_data_spacy.pt")
        self.results_dir = os.path.join(self.project_dir, 'results')
        os.makedirs(self.results_dir, exist_ok=True)