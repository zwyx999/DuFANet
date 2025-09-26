import numpy as np
import matplotlib.pyplot as plt
from IPython import display
import torch


def sampling(proportion, ground_truth):
    train = {}
    test = {}
    labels_loc = {}
    m = max(ground_truth)
    for i in range(m):
        indexes = [
            j for j, x in enumerate(ground_truth.ravel().tolist())
            if x == i + 1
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

def set_figsize(figsize=(3.5, 2.5)):
    display.set_matplotlib_formats('svg')
    plt.rcParams['figure.figsize'] = figsize

# 绘制分类地图并保存为PNG格式
def classification_map(map, ground_truth, dpi, save_path):
    fig = plt.figure(frameon=False)
    fig.set_size_inches(ground_truth.shape[1] * 2.0 / dpi,
                        ground_truth.shape[0] * 2.0 / dpi)
    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    fig.add_axes(ax)
    ax.imshow(map)
    fig.savefig(save_path, dpi=dpi)
    return 0

COLOR_MAPS = {
    "trento": {
        0: [58, 138, 71],
        1: [204, 180, 206],
        2: [150, 84, 54],
        3: [251, 193, 150],
        4: [137, 145, 200],
        5: [238, 45, 42],
        -1: [0, 0, 255],
    },
    "houston": {
        0: [84, 172, 72],
        1: [138, 187, 67],
        2: [67, 132, 91],
        3: [60, 132, 70],
        4: [146, 82, 53],
        5: [104, 189, 200],
        6: [255, 255, 255],
        7: [200, 177, 202],
        8: [219, 50, 43],
        9: [121, 36, 37],
        10: [55, 101, 166],
        11: [225, 220, 84],
        12: [219, 143, 52],
        13: [85, 48, 126],
        14: [228, 119, 91],
        -1: [0, 0, 0],
    },
    "augsburg": {
        0: [56, 108, 53],
        1: [228, 55, 38],
        2: [230, 240, 85],
        3: [170, 228, 49],
        4: [139, 222, 39],
        5: [174, 239, 235],
        6: [86, 132, 193],
        -1: [0, 0, 0],
    },
    "muufl": {
        0: [60, 132, 70],
        1: [84, 172, 72],
        2: [0, 204, 205],
        3: [146, 82, 53],
        4: [219, 50, 43],
        5: [104, 189, 200],
        6: [230, 230, 240],
        7: [200, 177, 202],
        8: [219, 143, 52],
        9: [225, 220, 84],
        10: [228, 119, 91],
        -1: [0, 0, 0],
    },
    "berlin": {
        0: [26, 162, 24],   # Forest
        1: [224, 224, 224], # Residential
        2: [215, 88, 88],   # Industrial
        3: [0, 204, 51],    # Low Plants
        4: [204, 153, 52],  # Soil
        5: [244, 231, 1],   # Allotment
        6: [204, 102, 204], # Commercial
        7: [0, 53, 255],    # Water
        -1: [0, 0, 0],      # Background
    }
}


def list_to_colormap(x_list, dataset_name="trento"):
    if dataset_name not in COLOR_MAPS:
        raise ValueError(f"Unsupported dataset colormap: {dataset_name}")
    cmap = COLOR_MAPS[dataset_name]
    y = np.zeros((x_list.shape[0], 3))
    for index, item in enumerate(x_list):
        if item in cmap:
            y[index] = np.array(cmap[item]) / 255.
    return y

def generate_png(total_iter, net, gt_hsi, device, total_indices, path, args):
    pred_test = []
    for X1, X2, y in total_iter:
        X1 = X1.to(device)
        X2 = X2.to(device)
        net.eval()
        with torch.no_grad():
            if args.model_type == "ms2canet":
                pred_test.extend(net(X1, X2)[0].cpu().argmax(axis=1).numpy())
            else:
                pred_test.extend(net(X1, X2).cpu().argmax(axis=1).numpy())
    gt = gt_hsi.flatten()
    x_label = np.zeros(gt.shape)
    for i in range(len(gt)):
        if gt[i] == 0:
            gt[i] = 17
            x_label[i] = 16
    gt = gt[:] - 1
    x_label[total_indices] = pred_test
    x = np.ravel(x_label)
    y_list = list_to_colormap(x, args.dataset_name)
    y_gt = list_to_colormap(gt, args.dataset_name)
    y_re = np.reshape(y_list, (gt_hsi.shape[0], gt_hsi.shape[1], 3))
    gt_re = np.reshape(y_gt, (gt_hsi.shape[0], gt_hsi.shape[1], 3))
    classification_map(y_re, gt_hsi, 300, path + '.png')
    classification_map(gt_re, gt_hsi, 300, path + '_gt.png')

def generate_all_png(all_iter, net, gt_hsi, device, all_indices, path, args):
    pred_test = []
    for X1, X2 in all_iter:
        X1 = X1.to(device)
        X2 = X2.to(device)
        net.eval()
        with torch.no_grad():
            if args.model_type == "ms2canet":
                pred_test.extend(net(X1, X2)[1].cpu().argmax(axis=1).detach().numpy())
            else:
                pred_test.extend(net(X1, X2).cpu().argmax(axis=1).detach().numpy())
    gt = gt_hsi.flatten()
    x_label = np.zeros(gt.shape)
    for i in range(len(gt)):
        if gt[i] == 0:
            gt[i] = 17
            x_label[i] = 16
    gt = gt[:] - 1
    x_label[all_indices] = pred_test
    x = np.ravel(x_label)
    y_list = list_to_colormap(x, args.dataset_name)
    y_gt = list_to_colormap(gt, args.dataset_name)
    y_re = np.reshape(y_list, (gt_hsi.shape[0], gt_hsi.shape[1], 3))
    gt_re = np.reshape(y_gt, (gt_hsi.shape[0], gt_hsi.shape[1], 3))
    classification_map(y_re, gt_hsi, 300, path + '.png')
    classification_map(gt_re, gt_hsi, 300, path + '_gt.png')
    print('------Get classification maps successful-------')
