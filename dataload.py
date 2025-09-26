import numpy as np
import scipy.io as sio

from sklearn.decomposition import PCA

def apply_pca(x, num_components):
    y = np.reshape(x, (-1, x.shape[2]))
    pca = PCA(n_components=num_components, whiten=True)
    y = pca.fit_transform(y)
    y = np.reshape(y, (x.shape[0], x.shape[1], num_components))

    return y

def load_dataset(args):
    assert args.dataset_name.lower() in ["augsburg", "muufl", "houston", "trento", "berlin"]

    if  args.dataset_name.lower() == "muufl":
        data = sio.loadmat('data/muufl/muufl.mat')
        hsi_data = data["hsi"]
        lidar_data = data['lidar_1'][..., 0]
        labels = data['gt']
        labels[labels == -1] = 0
    elif args.dataset_name.lower() == "augsburg":
        hsi_data = sio.loadmat('data/augsburg/data_HS_LR.mat')['data_HS_LR']
        lidar_data = sio.loadmat('data/augsburg/data_DSM.mat')['data_DSM']
        labels_train = sio.loadmat('data/augsburg/train_test_gt.mat')['train_data']
        labels_test = sio.loadmat('data/augsburg/train_test_gt.mat')['test_data']
        labels = labels_test + labels_train
    elif args.dataset_name.lower() == "houston":
        hsi_data = sio.loadmat('data/Houston/data_HS_HR.mat')['data_HS_HR']
        lidar_data = sio.loadmat('data/Houston/data_DSM_HR.mat')['DSM']
        labels_train =  sio.loadmat('data/Houston/TrainImage.mat')['TrainImage']
        labels_test = sio.loadmat('data/Houston/TestImage.mat')['TestImage']
        labels = labels_test + labels_train
    elif args.dataset_name.lower() == "trento":
        hsi_data = sio.loadmat('data/Trento/HSI.mat')['HSI']
        lidar_data = sio.loadmat('data/Trento/LiDAR.mat')['LiDAR']
        labels_train = sio.loadmat('data/Trento/TRLabel.mat')['TRLabel']
        labels_test = sio.loadmat('data/Trento/TSLabel.mat')['TSLabel']
        labels = labels_test + labels_train
    elif args.dataset_name.lower() == "berlin":
        hsi_data = sio.loadmat('data/berlin/data_HS_LR.mat')['data_HS_LR']
        lidar_data = sio.loadmat('data/berlin/data_SAR_HR.mat')['data_SAR_HR']
        if lidar_data.ndim == 3 and lidar_data.shape[2] > 1:
            lidar_data = lidar_data[..., -1:]
        labels_train = sio.loadmat('data/berlin/TrainImage.mat')['TrainImage']
        labels_test = sio.loadmat('data/berlin/TestImage.mat')['TestImage']
        labels = labels_test + labels_train
    pass
    return hsi_data, lidar_data, labels

def sampling(proportion, ground_truth):  #
    train = {}  #
    test = {}  #
    labels_loc = {}  #
    m = int(max(ground_truth))  #
    for i in range(m):  #
        indexes = [  #
            j for j, x in enumerate(ground_truth.ravel().tolist()) if x == i + 1
        ]
        np.random.shuffle(indexes)
        labels_loc[i] = indexes
        if proportion != 1:
            nb_val = max(int((1 - proportion) * len(indexes)), 3)
        else:
            nb_val = 0
        train[i] = indexes[:nb_val]
        test[i] = indexes[nb_val:]
    train_indexes = []
    test_indexes = []
    for i in range(m):
        train_indexes += train[i]
        test_indexes += test[i]
    np.random.shuffle(train_indexes)
    np.random.shuffle(test_indexes)
    return train_indexes, test_indexes

def sampling_with_bg(proportion, ground_truth):
    train = {}
    test = {}
    labels_loc = {}
    m = int(max(ground_truth))
    for i in range(m + 1):
        indexes = [
            j for j, x in enumerate(ground_truth.ravel().tolist()) if x == i
        ]
        np.random.shuffle(indexes)
        labels_loc[i] = indexes
        if proportion != 1:
            nb_val = max(int((1 - proportion) * len(indexes)), 3)
        else:
            nb_val = 0
        train[i] = indexes[:nb_val]
        test[i] = indexes[nb_val:]
    train_indexes = []
    test_indexes = []
    for i in range(m + 1):
        train_indexes += train[i]
        test_indexes += test[i]
    np.random.shuffle(train_indexes)
    np.random.shuffle(test_indexes)
    return train_indexes, test_indexes

def split_traintest(args, groundTruth):
    labels_loc = {}
    train = {}
    test = {}
    m = int(max(groundTruth))
    dataset_name = args.dataset_name.lower()
    if dataset_name == "augsburg":
        amount = [675, 1516, 192, 1342, 28, 82, 76]
    elif dataset_name == "muufl":
        amount = [150 for _ in range(11)]
    elif dataset_name == "houston":
        amount = [75 for _ in range(15)]
    elif dataset_name == "trento":
        amount = [129, 125, 105, 154, 184, 122]
    elif dataset_name == "berlin":
        amount = [150 for _ in range(9)]
    """
    if dataset_name == "augsburg":
        amount = [675, 1516, 192, 1342, 28, 82, 76]
    elif dataset_name == "muufl":
        amount = [150 for _ in range(11)]
    elif dataset_name == "houston":
        amount = [75 for _ in range(15)]
    elif dataset_name == "trento":
        amount = [129, 125, 105, 154, 184, 122]
    elif dataset_name == "berlin":
        amount = [150 for _ in range(9)]
    """

    for i in range(m):
        indices = [
            j for j, x in enumerate(groundTruth.ravel().tolist()) if x == i + 1
        ]

        np.random.shuffle(indices)
        labels_loc[i] = indices
        nb_val = int(amount[i])
        train[i] = indices[-nb_val:]
        test[i] = indices[:-nb_val]

    train_indices = []
    test_indices = []
    for i in range(m):
        train_indices += train[i]
        test_indices += test[i]
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)
    return train_indices, test_indices
