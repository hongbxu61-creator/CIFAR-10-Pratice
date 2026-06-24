
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torchvision
from torchvision.transforms import v2


train_data=torchvision.datasets.CIFAR10(root='./data'
                                        ,train=True,
                                        download=True,
                                        transform=v2.Compose([
                                            v2.ToImage(),
                                            v2.ToDtype(torch.float32,scale=True),
                                            v2.Normalize((0.5,0.5,0.5,),(0.5,0.5,0.5))
                                        ]))
test_data=torchvision.datasets.CIFAR10(root='./data',
                                       train=False,
                                       download=True,
                                       transform=v2.Compose([
                                           v2.ToImage(),
                                           v2.ToDtype(torch.float32, scale=True),
                                           v2.Normalize((0.5,0.5,0.5,),(0.5,0.5,0.5))

                                       ]))
if __name__=='__main__':
    train_loader=torch.utils.data.DataLoader(train_data,batch_size=64,shuffle=True,num_workers=2)
    test_loader=torch.utils.data.DataLoader(test_data,batch_size=64,shuffle=True,num_workers=2)

    image,label=train_data[0]

    class_names=['plane,','car','bird','cat','deer','dog','frog','horse','ship','truck']

    class NeuralNet(nn.Module):
        def __init__(self):
            super().__init__()

            self.conv1=nn.Conv2d(3,12,5)#size(12,28,28)     #3--in_channels:指输入通道数，进来的图片有多少个图层就输入多少；
            #12--out_channels:输出通道数，代表提取出多少不同的特征；5代表卷积核的尺寸：5*5的小方格 #以5*5卷积核为例子，是将图片的5*5的tensor里面的每个元素与对应位置的卷积核数相乘，然后得到一个5*5的临时矩阵，然后各个元素进行相加得到一个数
            self.pool=nn.MaxPool2d(2,2)#(12,14,14)
            self.conv2=nn.Conv2d(12,24,5)#(24,10,10)->(24,5,5)
            self.fc1=nn.Linear(24*5*5,120)#24是24个经过池化层得出的不同特征图 #权重矩阵大小[120,600]
            self.fc2 = nn.Linear(120, 84)
            self.fc3=nn.Linear(84,10)

        def forward(self,x):
            x=self.conv1(x)
            x=F.relu(x)
            x=self.pool(x)

            x=self.conv2(x)
            x=F.relu(x)
            x=self.pool(x)



            x=torch.flatten(x,1) #

            x=F.relu(self.fc1(x))
            x=F.relu(self.fc2(x))
            x=self.fc3(x)

            return x


    net=NeuralNet()
    loss_function=nn.CrossEntropyLoss()
    optimizer=optim.SGD(net.parameters(),lr=1e-3,momentum=0.9)#lr为学习率

    for epoch in range(100):
        print('Training Epoch: %d'%epoch)

        running_loss=0.0
        for i,data in enumerate(train_loader,0): #0是起始计数值
            image,label=data

            optimizer.zero_grad()

            output=net(image)
            loss=loss_function(output,label)#先看label标签然后通过标签去找对应标签output的第label的值,进行计算，然后32个进行平均值计算得到
            loss.backward()
            optimizer.step()

            running_loss+=loss.item()

        print(f'Loss:{running_loss/len(train_loader):.4f}')

    torch.save(net.state_dict(),'trained_net.pth')#net.state_dict()是一个字典,将weight,bias存入到指定路径文件
    net=NeuralNet()
    net.load_state_dict(torch.load('trained_net.pth'))

    correct=0
    total=0

    net.eval()
    with torch.no_grad():
        for data in test_loader:
            image,labels=data
            outputs=net(image)
            _,predicted=torch.max(outputs,1)
            total+=labels.size(0)
            correct+=(predicted==labels).sum().item()

    accuracy=100*correct/total

    print(f'Accuracy of the network on the 10000 test images: {accuracy} %')

    new_transform=v2.Compose([
        v2.Resize((32,32)),
        v2.ToTensor(),
        v2.Normalize((0.5,0.5,0.5,),(0.5,0.5,0.5,)),

    ])
    ################
    def load_image(image_path):
        image = Image.open(image_path)
        image=new_transform(image)
        image=image.unsqueeze(0)#通过上面操作获得的是[3,32,32]的张量，但进行计算必须有四个维度,batch,channel,height,width],这里相当于添加一个维度在0位置上
        return image


    image_paths=['example.jpg','example2.jpg']
    image=[load_image(img) for img in image_paths]

    net.eval()
    with torch.no_grad():
        for image in image:
            output=net(image)
            _,predicted=torch.max(output,1)#1是在dim行维度查找最大分的图，第0个返回值是得分数字，第二个返回值是最大值索引
            print(f'Predicted:{class_names[predicted.item()]}')


