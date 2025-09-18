from dataset import SegmentationDataset

root = "/home/groups/comp3710/OASIS"

train_ds = SegmentationDataset(root, "train", 128)
print("train size:", len(train_ds), "num_classes:", train_ds.num_classes)
x, y = train_ds[0]
print("x:", x.shape, "y:", y.shape, "train labels:", y.argmax(0).unique().tolist())

val_ds = SegmentationDataset(root, "validate", 128, num_classes=train_ds.num_classes)
print("val size:", len(val_ds))
xv, yv = val_ds[0]
print("val x/y shapes:", xv.shape, yv.shape)
