import numpy as np
from sklearn import preprocessing
import torch
import torch.nn as nn
import torch.optim as optim
import time
from set.obtain_patches import generate_iter, report_metrics
from set import colormap
from models import *
from torch.optim.lr_scheduler import MultiStepLR
from options import OptInit
from dataload import load_dataset, sampling, sampling_with_bg, split_traintest, apply_pca
import os
from models.AsyFFNet import Bottleneck
def create_data_loader(args):
    hsi, lidar, y = load_dataset(args)

    hsi_patch_size = args.hsi_patch_size
    lidar_patch_size = args.lidar_patch_size
    hsi_patch_padding = int(hsi_patch_size // 2)
    lidar_patch_padding = int(lidar_patch_size // 2)
    logger = args.logger

    all_samples = np.prod(y.shape)

    logger.info("hsi data shape: {}".format(hsi.shape))
    logger.info("Lidar data shape:{}".format(lidar.shape))
    logger.info("Label shape:{}".format(y.shape))
    # pca
    logger.info("\n... ... PCA tranformation ... ...")
    hsi = apply_pca(hsi, args.pca_components)
    logger.info("Data shape after PCA: {}".format(hsi.shape))

    hsi_all_data = hsi.reshape(np.prod(hsi.shape[:2]), np.prod(hsi.shape[2:]))
    lidar_all_data = lidar.reshape(np.prod(lidar.shape[:2]),)

    gt = y.reshape(
        np.prod(y.shape[:2]),
    )
    gt = gt.astype(np.int_)

    assert args.num_classes == max(gt)

    logger.info("num_classes = {}".format(args.num_classes))
    # 归一化
    hsi_all_data = preprocessing.scale(hsi_all_data)
    hsi_data = hsi_all_data.reshape(hsi.shape[0], hsi.shape[1], hsi.shape[2])
    whole_data_hsi = hsi_data
    # padding
    padded_data_hsi = np.pad(
        whole_data_hsi,
        ((hsi_patch_padding, hsi_patch_padding), (hsi_patch_padding, hsi_patch_padding), (0, 0)),
        "constant",
        constant_values=0,
    )

    lidar_all_data = preprocessing.scale(lidar_all_data)
    lidar_data = lidar_all_data.reshape(lidar.shape[0], lidar.shape[1])
    whole_data_lidar = lidar_data
    padded_data_lidar = np.pad(
        whole_data_lidar,
        ((lidar_patch_padding, lidar_patch_padding), (lidar_patch_padding, lidar_patch_padding)),
        "constant",
        constant_values=0,
    )
    logger.info("\n... ... create train & test data ... ...")
    train_indices, test_indices = split_traintest(args, gt)

    total_samples = len(train_indices) + len(test_indices)
    _, all_indices = sampling_with_bg(1, gt)
    _, total_indices = sampling(1, gt)
    train_samples = len(train_indices)
    logger.info("Train size:{}".format(train_samples))
    test_samples = total_samples - train_samples
    logger.info("Test size: {}".format(test_samples))

    class_names = {}
    if args.dataset_name.lower() == "augsburg":
        class_names = {
            1: "Forest",
            2: "Residential Area",
            3: "Industrial Area",
            4: "Low Plants",
            5: "Allotment",
            6: "Commercial Area",
            7: "Water"
        }
    elif args.dataset_name.lower() == "muufl":
        class_names = {
            1: "Trees",
            2: "Grass pure",
            3: "Grass groundsurface",
            4: "Dirt and sand",
            5: "Road materials",
            6: "Water",
            7: "Building shadow",
            8: "Building",
            9: "Sidewalk",
            10: "Yellow curb",
            11: "Cloth panels"
        }
    elif args.dataset_name.lower() == "houston":
        class_names = {
            1: "Healthy grass",
            2: "Stressed grass",
            3: "Synthetic grass",
            4: "trees",
            5: "soil",
            6: "Water",
            7: "Residential",
            8: "Commercial",
            9: "Road",
            10: "Highway",
            11: "Railway",
            12: "Parking lot1",
            13: "Parking lot2",
            14: "tennis Court",
            15: "Running track"
        }
    elif args.dataset_name.lower() == "trento":
        class_names = {
            1: "Apples",
            2: "Buildings",
            3: "Ground",
            4: "Woods",
            5: "Vineyard",
            6: "Roads"
        }
    elif args.dataset_name.lower() == "berlin":
        class_names = {
            1: "Forest",
            2: "Residential Area",
            3: "Industrial Area",
            4: "Low Plants",
            5: "Soil",
            6: "Allotment",
            7: "Commercial Area",
            8: "Water"
        }

    logger.info("\nClass distribution:")
    for c in range(1, args.num_classes + 1):
        class_train_count = np.sum(gt[train_indices] == c)
        class_total_count = np.sum(gt == c)
        class_test_count = class_total_count - class_train_count


        class_name = class_names.get(c, f"Class {c}")

        logger.info(f"{class_name}: Train samples = {class_train_count}, Test samples = {class_test_count}")


    logger.info("\nClass distribution:")
    for c in range(1, args.num_classes + 1):
        class_train_count = np.sum(gt[train_indices] == c)
        class_total_count = np.sum(gt == c)
        class_test_count = class_total_count - class_train_count
        logger.info(f"Class {c}: Train samples = {class_train_count}, Test samples = {class_test_count}")

    logger.info("\n-----Selecting Small Cube from the Original Cube Data-----")
    train_iter, test_iter, total_iter, all_iter = generate_iter(
        train_samples,
        train_indices,
        test_samples,
        test_indices,
        total_samples,
        total_indices,
        all_samples,
        all_indices,
        whole_data_hsi,
        whole_data_lidar,
        hsi_patch_padding,
        lidar_patch_padding,
        padded_data_hsi,
        padded_data_lidar,
        gt,
        args,
    )

    return train_iter, test_iter, total_iter, all_iter, y, total_indices, all_indices


def test(model, test_loader, args):
    count = 0  #
    model.eval()
    y_pred_test = 0
    y_test = 0
    for hsi_data, lidar_data, labels in test_loader:
        hsi_data, lidar_data = hsi_data.to(args.device), lidar_data.to(args.device)

        if args.model_type == 'ms2canet': # only use output1
            output, _, _ = model(hsi_data, lidar_data)
        elif args.model_type == 'coupledcnn':
            output, _, _ = model(hsi_data, lidar_data)
        else:
            output = model(hsi_data, lidar_data)
        output = np.argmax(output.detach().cpu().numpy(), axis=1)
        if count == 0:
            y_pred_test = output
            y_test = labels
            count = 1
        else:
            y_pred_test = np.concatenate((y_pred_test, output))
            y_test = np.concatenate((y_test, labels))

    return y_pred_test, y_test


def main():
    args = OptInit().get_args()

    start = time.time()
    for i in range(args.times):
        train_loader, test_iter, total_iter, all_iter, y, total_indices, all_indices = create_data_loader(args)


        if args.model_type.lower() == "s2atnet":
            model = S2ATNet(args.num_classes,num_tokens=args.num_tokens).to(args.device)
        elif args.model_type.lower() == "asyffnet":
            model = AsyFFNet(
                hsi_channels=args.hsi_channels,
                sar_channels=args.lidar_channels,
                hidden_size=64,
                block=Bottleneck,
                num_parallel=2,
                num_reslayer=2,
                num_classes=args.num_classes
            ).to(args.device)
        elif args.model_type.lower() == "macn":
            model = MACN(
                num_classes=args.num_classes,
                num_tokens=args.num_tokens
            ).to(args.device)
        elif args.model_type.lower() == "hct":
            model = HCTnet(num_classes=args.num_classes).to(args.device)
        elif args.model_type.lower() == "crosshl":
            model = CrossHL_Transformer(FM=64, NC=30, NCLidar=1,Classes=args.num_classes, patchsize=11).to(args.device)

        elif args.model_type.lower() == "ms2canet":  # todo 3个loss
            para_tune = False
            if args.dataset_name.lower() == "houston":
                para_tune = True
            model = ms2canet(NC=args.hsi_channels, Classes=args.num_classes, FM=64, para_tune=para_tune).to(args.device)
        elif args.model_type.lower() == "exvit":
            model = MViT(
                num_classes=args.num_classes,
                num_patches=[args.hsi_channels, args.lidar_channels],
                patch_size=args.hsi_patch_size,
            ).to(args.device)
        elif args.model_type.lower() == "proposed":
            model = DuFANet(
                patch_size=args.hsi_patch_size,
                num_patches=[args.hsi_channels, args.lidar_channels],
                num_classes=args.num_classes,
            ).to(args.device)
        elif args.model_type.lower() == "s2enet":
            model = S2ENet(
                input_channels=args.hsi_channels,
                input_channels2=args.lidar_channels,
                n_classes=args.num_classes,
                patch_size=args.hsi_patch_size
            ).to(args.device)
        else:
            raise ValueError(f"Unsupported model type: {args.model_type}")
        args.logger.info("\n\n========== Model Architecture ==========")
        args.logger.info(model)  # 打印模型结构
        args.logger.info("=" * 50 + "\n")
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        args.logger.info(f"Total Parameters: {total_params:,}")
        args.logger.info(f"Trainable Parameters: {trainable_params:,}")
        args.logger.info("=" * 50 + "\n")

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        milestones = [50, 150, 220]
        lr_scheduler = MultiStepLR(optimizer, milestones, gamma=0.2, last_epoch=-1)
        total_loss = 0
        best_loss = 100.0

        tic1 = time.perf_counter()
        best_loss = [float('inf'),float('inf'),float('inf')]
        best_model_paths = ''
        for epoch in range(args.epochs):
            model.train()
            for j, (hsi_data, lidar_data, label) in enumerate(train_loader):
                hsi_data, lidar_data, label = (
                    hsi_data.to(args.device),
                    lidar_data.to(args.device),
                    label.to(args.device),
                )
                if args.model_type == 'ms2canet':
                    output1, output2, output3 = model(hsi_data, lidar_data)
                    loss1 = criterion(output1, label)
                    loss2 = criterion(output2, label)
                    loss3 = criterion(output3, label)
                    loss = loss1 + loss2 + loss3

                elif args.model_type == 'coupledcnn':
                    output1, output2, output3 = model(hsi_data, lidar_data)
                    loss1 = criterion(output1, label)
                    loss2 = criterion(output2, label)
                    loss3 = criterion(output3, label)
                    loss = 0.01*loss1 + 0.01*loss2 + 1*loss3
                else:
                    output = model(hsi_data, lidar_data)
                    loss = criterion(output, label)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            args.logger.info(
                "[%d-Epoch: %d]   [loss avg: %.4f]   [current loss: %.4f]"
                % (i + 1, epoch + 1, total_loss / (epoch + 1), loss.item())
            )
            lr_scheduler.step()

            if loss.item() < best_loss[0]:
                best_loss[2] = best_loss[1]
                best_loss[1] = best_loss[0]
                best_loss[0] = loss.item()
                torch.save(model.state_dict(), f"{args.work_dirs}/{i + 1}_best_model.pth")
            elif loss.item() < best_loss[1]:
                best_loss[2] = best_loss[1]
                best_loss[1] = loss.item()
            elif loss.item() < best_loss[2]:
                best_loss[2] = loss.item()
        args.logger.info("Finished Training")
        toc1 = time.perf_counter()

        # test
        tic2 = time.perf_counter()
        y_pred_test, y_test = test(model, test_iter, args)
        toc2 = time.perf_counter()

        classification, oa, confusion, each_acc, aa, kappa = report_metrics(y_test, y_pred_test)
        classification = str(classification)

        oa = f"{oa:.2f}"
        aa = f"{aa:.2f}"
        kappa = f"{kappa:.2f}"
        each_acc = [f"{x:.2f}" for x in each_acc]

        Training_Time = toc1 - tic1
        Test_time = toc2 - tic2
        args.logger.info(f"{Training_Time:.2f} Training_Time (s)")
        args.logger.info(f"{Test_time:.2f} Test_time (s)")

        args.logger.info(f"{oa} Overall accuracy (%)")
        args.logger.info(f"{aa} Average accuracy (%)")
        args.logger.info(f"{kappa} Kappa accuracy (%)")
        args.logger.info(f"\n{each_acc} Each accuracy (%)")
        args.logger.info(f"\n{classification}")
        args.logger.info(f"\n{confusion}")

        args.logger.info("------Get classification results successful-------")
    end = time.time()
    args.logger.info("Total running time: {:.2f} s".format(end - start))

    color_map_dir = os.path.join(args.color_map_dir, f'{args.model_type}_{args.dataset_name}_{i}')
    if not os.path.exists(color_map_dir):
        os.makedirs(color_map_dir)
    colormap.generate_png(
        total_iter, model, y, args.device, total_indices, os.path.join(color_map_dir, f'color_map'), args)
    colormap.generate_all_png(
        all_iter, model, y, args.device, all_indices, os.path.join(color_map_dir, f'all_color_map'), args)


if __name__ == "__main__":
    main()  #