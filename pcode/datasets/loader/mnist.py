import torchvision
import torchvision.transforms as transforms


def define_mnist_folder(root, is_train, transform, target_transform, download):
    return torchvision.datasets.MNIST(root=root, train=is_train, transform=transform, download=download)


def define_emnist_folder(root, is_train, transform, target_transform, download):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = torchvision.datasets.EMNIST(root=root, 
                                          split="letters", 
                                          train=is_train, 
                                          transform=transform, 
                                          download=download)
    
    dataset.targets = dataset.targets - 1
    return dataset
