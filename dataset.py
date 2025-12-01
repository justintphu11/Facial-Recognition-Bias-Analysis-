#This is the dataset.py file that handles everything related with getting a single
#data sample ready for training the model, which includes loading the image, 
#preprocessing the image, and augmenting the image if necessary.
from torch.utils.data import Dataset
import torch
from PIL import Image
import os

#Custom dataset class for CelebA dataset
class CelebADataset(Dataset):
    #Initialize the dataset with dataframe, image directory, and optional transforms
    #Note that when you pass in a dataframe, an image directory, and transforms as
    #arguments to this class, it basically creates a CelebADataset object with the 
    #arguments stored as attributes of the CelebADataset object. Thus, you can access
    #these attributes as local variables using self.attribute_name within this class.
    def __init__(self, df, img_dir, transform = None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
    #Determine the length of the dataset
    def __len__(self):
        return len(self.df)
    #Get a single data sample (image and labels) at the given index
    def __getitem__(self, idx):
        #Obtain the image folder path and merge with image file name to get full image path
        img_path = os.path.join(self.img_dir, self.df.loc[idx, 'image_id'])
        #Load the image using PIL and convert to RGB format
        image = Image.open(img_path).convert('RGB')
        #Get the corresponding labels for the image and convert into a tensor
        labels = torch.tensor(self.df.iloc[idx, 1:41].values.astype('float32'))
        #If there are any transforms specified upon initialization, apply them to the image
        if self.transform:
            image = self.transform(image)
        return image, labels