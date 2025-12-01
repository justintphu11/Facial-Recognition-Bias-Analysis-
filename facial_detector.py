import kagglehub
import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import CelebADataset
from torch.utils.data import DataLoader
from torchvision import transforms
from custom_nn import CelebACNN
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay

if __name__=="__main__":
    #Download the CelebA dataset from Kaggle
    path = kagglehub.dataset_download("jessicali9530/celeba-dataset")
    #print(path)
    #This is the basic starting path to the entire datset
    basic_path = r'/Users/justinphu/.cache/kagglehub/datasets/jessicali9530/celeba-dataset/versions/2/'
    #Uncomment the line below to use in Google Colab
    #basic_path = path
    #This is the path to the img_align_celeba folder in the dataset, but there is an additional
    #layer of img_align_celeba folder within it.
    # file_path = r'/Users/justinphu/.cache/kagglehub/datasets/jessicali9530/celeba-dataset/versions/2/img_align_celeba'
    file_path = os.path.join(basic_path, 'img_align_celeba')
    #This is the path that gives access to all images
    img_dir = os.path.join(file_path, 'img_align_celeba')

    #Read in the partition file as a dataframe to see how many images are in each partition (training, validation, testing)
    partitions = pd.read_csv(os.path.join(basic_path,'list_eval_partition.csv'), skiprows = 1, names=["image_id", "partition"])
    #print(partitions['partition'].value_counts())

    #Read in the attributes file where it has the file name and its corresponding 40 labels as a dataframe
    attributes = pd.read_csv(os.path.join(basic_path, 'list_attr_celeba.csv'))
    #Rename the 'index' column to be a column called 'image_id' so that we can merge this dataframe with partitions dataframe,
    #thus allowing us to directly match each image with its labels and corresponding partition.
    attributes.rename(columns={'index':'image_id'}, inplace=True)
    #Merge the two dataframes based on matching image_id column values
    df = attributes.merge(partitions, on='image_id')
    #Change the label values from -1 and 1 to 0 and 1 so that it is in one hot encoding format
    df.iloc[:,1:41] = (df.iloc[:, 1:41]==1).astype(int)

    #Extract the partitions into their respective dataframes
    train_df = df[df['partition']==0]
    val_df = df[df['partition']==1]
    test_df = df[df['partition']==2]

    #Note that we do not need to use haar cascades or MCTNN to detect faces in this dataset
    #since all images are already cropped to show the face region clearly by the researchers.
    #Thus, we can directly use these images for training our facial attribute detector model
    #in the form of a CNN.
    #We first create a transforms pipeline to preprocess and augment the images before passing
    #them to the dataloaders.
    train_transforms = transforms.Compose([
        transforms.Resize((64,64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5])
    ])

    #In the dataset.py file, we created a custom dataset class to handle everything related
    #with getting a single data sample ready for training the model, which includes loading,
    #preprocessing, and augmentation. We apply this custom dataset class to each partition
    #to create their respective datasets. The Dataset retrieves our dataset’s features and
    #labels one sample at a time.
    train_dataset = CelebADataset(train_df, img_dir, transform = train_transforms)
    val_dataset = CelebADataset(val_df, img_dir, transform = val_transforms)
    test_dataset = CelebADataset(test_df, img_dir, transform=val_transforms)

    #Now, we can create the dataloaders for each partition using the custom dataset class.
    #Dataloaders take care of batching, shuffling, and providing these samples to the model
    #during training and evaluation. This speeds up data retrieval and processing, as it
    #passes samples in mini batches rather than one at a time when training the model.

    #The num_workers parameter determines how many CPU processes load data in parallel.
    #PyTorch uses multiple worker processes (one per CPU core, typically) to load and preprocess batches in parallel.
    #This means while your GPU is training on batch N, the workers are already loading and transforming batch N+1, so
    #the GPU doesn’t sit idle waiting for data.
    #When num_workers is set to 0, data is loaded in the main process, which can create a bottleneck if data loading and preprocessing are slow.
    #Setting num_workers to a higher value (like 2 or 4) allows multiple batches to be prepared in parallel, improving throughput.
    #But setting it too high can lead to diminishing returns due to overhead from managing multiple processes,
    #and can also increase memory usage since each worker may hold its own copy of the dataset.
    #This is because each worker is a separate process, as every worker loads its own copy of dataset metadata and transformation code,
    #and each worker holds a few pre-fetched batches in memory that are ready to be sent to the GPU.
    train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)
    val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=True, num_workers=2)
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=True, num_workers=2)

    #Now that we have the dataloaders ready, we can define our CNN model for facial attribute detection.
    model = CelebACNN(num_classes = 40)
    #Move the model to GPU if available for faster training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    #Now we define the loss function that we will use to classify the loss for each of the 40 attributes.
    criterion = nn.BCEWithLogitsLoss()
    #Define the optimizer to update the model's weights during training
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay = 1e-5)

    # 🔹 Added LR scheduler for adaptive learning rate
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    '''
    num_epochs = 20  # Increased epochs for early stopping to work
    best_val_loss = float("inf")
    patience = 5  # 🔹 Stop if no improvement for 5 epochs
    patience_counter = 0

    #Now we can start the training loop for the model using the training and validation dataloaders
    for epoch in range(num_epochs):
        #Training phase
        model.train()
        #Initialize running loss for the epoch
        running_loss = 0.0

        #Iterate over batches of images and labels from the training dataloader
        for images, labels in train_dataloader:
            #Move images and labels to the appropriate device that the model is on
            images, labels = images.to(device), labels.to(device).float()

            #Zero the gradients before backpropagation
            optimizer.zero_grad()
            #Forward pass through the model
            outputs = model(images)
            #Compute the loss between the predicted outputs and true labels
            loss = criterion(outputs, labels)
            #Backpropagation and optimization step
            loss.backward()
            optimizer.step()

            #Accumulate the loss for the epoch
            running_loss += loss.item()

        #Once all batches are procesed during the current epoch, compute the average loss
        avg_train_loss = running_loss / len(train_dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_train_loss:.4f}")

        #Validation phase can begin
        model.eval()
        val_loss = 0.0
        #Disable gradient calculation/tracking for validation to save memory and computations
        with torch.no_grad():
            for images, labels in val_dataloader:
                images, labels = images.to(device), labels.to(device).float()
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_dataloader)
        print(f"Validation Loss: {avg_val_loss:.4f}")
        # ---------------------- EARLY STOPPING LOGIC ----------------------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    print("Training complete. Best model saved as 'best_model.pth'.")
    '''

    '''
    #Testing phase with the best model version
    model.load_state_dict(torch.load("best_model.pth"))
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
      for images, labels in test_dataloader:
        images, labels = images.to(device), labels.to(device).float()
        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss += loss.item()
    avg_test_loss = test_loss / len(test_dataloader)
    print(f"Test Loss: {avg_test_loss:.4f}")
    '''
    model.load_state_dict(torch.load('best_model.pth', map_location=torch.device('cpu')))
    model.eval()
    probs_list = []
    preds_list = []
    y_true_list = []

    with torch.no_grad():
        for images, labels in DataLoader(test_dataset, batch_size=128, shuffle=False):
            images = images.to(device)
            #This outputs logits, which are the raw, unbounded real numbers
            #Every instance has a corresponding list of 40 logits each, where
            #each logit represents the model's confidence before the sigmoid activation.
            #For example, the first test instance can have a list of logits like 
            #[-2.3, 0.7, 5.1, ..., 1.3], where the length of this logit list is 40.
            outputs = model(images)
            #We then input this set of individual logit lists into a sigmoid function to
            #convert each logit into a probability between 0 and 1.
            probs = torch.sigmoid(outputs).cpu()
            #Based on the computed value from the sigmoid function, we label probabilities
            #over 0.5 as True (1) and probabilities under 0.5 as False (0). This gives us
            #a binary tensor of shape [num_samples, 40] full of 0's and 1's that match the shape
            #of the ground truth label tensor.
            preds = (probs > 0.5).int()
        
            # Store each batch’s results
            probs_list.append(probs)
            preds_list.append(preds)
            y_true_list.append(labels)
    
    # Combine all lists into full tensors
    probs = torch.cat(probs_list, dim=0)
    preds = torch.cat(preds_list, dim=0)
    y_test = torch.cat(y_true_list, dim=0)
    
    ###Compute the Micro F1 score
    y_true_np = y_test.numpy()
    y_pred_np = preds.numpy()

    micro_f1 = f1_score(y_true_np, y_pred_np, average='micro')
    print("Micro F1:", micro_f1)
    ####

    attr_names = ["5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes", "Bald",
    "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair", "Blurry", "Brown_Hair",
    "Bushy_Eyebrows", "Chubby", "Double_Chin", "Eyeglasses", "Goatee", "Gray_Hair",
    "Heavy_Makeup", "High_Cheekbones", "Male", "Mouth_Slightly_Open", "Mustache",
    "Narrow_Eyes", "No_Beard", "Oval_Face", "Pale_Skin", "Pointy_Nose", "Receding_Hairline",
    "Rosy_Cheeks", "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair", "Wearing_Earrings",
    "Wearing_Hat", "Wearing_Lipstick", "Wearing_Necklace", "Wearing_Necktie", "Young"]

    #Creating a dictionary where each pair of columns represents an attribute's
    #true labels and predicted labels (from the model)
    data = {}

    #For each attribute, input two key-value pairs that represent the attribute's
    #true labels and the attribute's predicted labels. So each pair of columns
    #will contain the true and predicted labels for all test instances.
    #Then, we turn this dictionary into a dataframe
    for i, name in enumerate(attr_names):
        data[f"{name}_true"] = y_test[:, i].numpy()
        data[f"{name}_pred"] = preds[:, i].numpy()
    comparison_df = pd.DataFrame(data)

    #Create Confusion Matrices for each facial attribute and save them in a pdf file
    #with PdfPages("Gender_based_confusion_matrices.pdf") as pdf:
    #    for x in range(0, len(comparison_df.columns), 2):
    #        cm = confusion_matrix(comparison_df.iloc[:, x], comparison_df.iloc[:, x+1])
    #        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    #        disp.plot(cmap=plt.cm.Blues)
    #        plt.title(f"Confusion Matrix for {attr_names[x // 2]}")
    #        pdf.savefig()   # Save the current figure into the PDF
    #        plt.close()
            
    #We now create a function that takes in the dataframe that has the actual labels and predictions
    #for each instance in consecutive columns, the specific demographic attribute that we
    #are focused on, and the set of attribute names that we are working with to create a dataframe
    #that shows the performance metrics for each demographic attribute for each facial attribute.
    def evaluate_all_attributes_by_group(df, group_attr, attributes):
        results = []
        #For each possible attribute, we look at its true label column and its prediction column
        for attr in attributes:
            y_true_col = f"{attr}_true"
            y_pred_col = f"{attr}_pred"
            #We now subset/group the rows so that we only work with instances that satisfy vs
            #don't satisfy the attribute that we are comparing for biases. For example,
            #we subset instances to group all the male instances into one group, while all the
            #female instances are in another group.
            for group_value, group_name in zip([1, 0], [f"{group_attr}=1", f"{group_attr}=0"]):
                #This helps to find the rows where the group attribute is actually true or false
                separator = df[df[f"{group_attr}_true"] == group_value]
                #Based on the rows where the group attribute is true or false,
                #we obtain the true label column of the specific attribute that we are on, 
                #as well as the prediciton column of the specific attribute that we are on
                y_true = separator[y_true_col]
                y_pred = separator[y_pred_col]
                #Then based on these specific instances, we compute the metrics of that 
                #instances true label vs its prediction to see how well the model performed.
                metrics = {
                    "Group": group_name,
                    "Attribute": attr,
                    "Subset Size": len(separator),
                    "Accuracy": accuracy_score(y_true, y_pred),
                    "Precision": precision_score(y_true, y_pred, zero_division=0),
                    "Recall": recall_score(y_true, y_pred, zero_division=0),
                    "F1 Score": f1_score(y_true, y_pred, zero_division=0)
                }
                results.append(metrics)
    
        df_metrics = pd.DataFrame(results)
        pivot = df_metrics.pivot(index="Attribute", columns="Group")

        # Compute absolute gaps
        pivot["Accuracy_gap"] = pivot["Accuracy"][f"{group_attr}=1"] - pivot["Accuracy"][f"{group_attr}=0"]
        pivot["Precision_gap"] = pivot["Precision"][f"{group_attr}=1"] - pivot["Precision"][f"{group_attr}=0"]
        pivot["Recall_gap"] = pivot["Recall"][f"{group_attr}=1"] - pivot["Recall"][f"{group_attr}=0"]
        pivot["F1_gap"] = pivot["F1 Score"][f"{group_attr}=1"] - pivot["F1 Score"][f"{group_attr}=0"]

        return pivot
    
    #Function to compute the relative gap between the performance metrics of 
    #two demographic groups
    def relative_gap_computer(group1_metric, group2_metric):
        denom = (group1_metric + group2_metric) / 2
        return abs(group1_metric - group2_metric) / denom if denom != 0 else 0
    
    #Creates a data frame showcasing the performance gaps and the relative gaps 
    #between the demographic groups for each facial attribute. Note that if the 
    #performance gap is positive, that means the Male instances had a higher score
    #in that performance metric, and if the gap is negative, then the Female instances
    #had a higher score in that performance metric.
    def compute_relative_gaps(df, facial_attrs, group_attr):
        results = []
        for x in facial_attrs:
            accuracy_gap = df.loc[x, "Accuracy_gap"].item()
            relative_accuracy = relative_gap_computer(df.loc[x, ("Accuracy", f"{group_attr}=1")], df.loc[x, ("Accuracy", f"{group_attr}=0")])
            precision_gap = df.loc[x, "Precision_gap"].item()
            relative_precision = relative_gap_computer(df.loc[x, ("Precision", f"{group_attr}=1")], df.loc[x, ("Precision", f"{group_attr}=0")])
            recall_gap = df.loc[x, "Recall_gap"].item()
            relative_recall = relative_gap_computer(df.loc[x, ("Recall", f"{group_attr}=1")], df.loc[x, ("Recall", f"{group_attr}=0")])
            F1_gap = df.loc[x, "F1_gap"].item()
            relative_F1 = relative_gap_computer(df.loc[x, ("F1 Score", f"{group_attr}=1")], df.loc[x, ("F1 Score", f"{group_attr}=0")])
            relative_metrics = {
                "Attribute" : x, 
                "Accuracy Gap" : accuracy_gap, 
                "Relative Accuracy" : relative_accuracy, 
                "Precision Gap" : precision_gap, 
                "Relative Precision" : relative_precision, 
                "Recall Gap" : recall_gap, 
                "Relative Recall" : relative_recall, 
                "F1 Gap" : F1_gap, 
                "Relative F1" : relative_F1
            }
            results.append(relative_metrics)
        return pd.DataFrame(results)
    
    #Function to plot the metric gaps and relative scores into a nice table
    def plot_table(df, demographic_attr):
        # Round for readability
        df_rounded = df.round(3)
    
        # Dynamically set figure size based on content
        n_rows, n_cols = df_rounded.shape
        fig_width = max(8, n_cols * 1.2)
        fig_height = max(0.5 * n_rows, 5)

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        ax.axis("off")

        # Create table
        table = ax.table(
            cellText=df_rounded.values,
            colLabels=df_rounded.columns,
            loc="center",
            cellLoc="center",
            colLoc="center"
        )

        # Adjust font and scale for better spacing
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.6)  # widen & heighten cells

        # Add visible black borders
        for key, cell in table.get_celld().items():
            cell.set_linewidth(1.2)
            cell.set_edgecolor("black")

        # Make header bold
        for j in range(n_cols):
            table[(0, j)].set_text_props(weight='bold')
        # Title
        ax.set_title(f"Performance Metrics Based on {demographic_attr}", fontweight="bold", fontsize=14, pad=20)
        plt.tight_layout()
        plt.show()


    #1. Male vs Female Bias Analysis
    #I manually filtered the attributes that apply to both Males and Females
    gender_attrs_names = ["Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
    "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair", "Brown_Hair",
    "Bushy_Eyebrows", "Chubby", "Double_Chin", "Eyeglasses", "Gray_Hair",
    "High_Cheekbones", "Mouth_Slightly_Open", "Narrow_Eyes", "No_Beard", "Oval_Face", "Pale_Skin", 
    "Pointy_Nose", "Smiling", "Straight_Hair", "Wavy_Hair", "Wearing_Hat", "Young"]
    #Created a general dataframe of the model's performance metrics for each gender 
    #based on the given facial attribute.
    #UNCOMMENT THESE OUT IF NEED TO OUTPUT
    #THESE ARE THE LINES OF CODE THAT SHOULD BE OUTPUT FOR EACH DEMOGRAPHIC BEING COMPARED
    ##male_bias_df = evaluate_all_attributes_by_group(comparison_df, "Male", gender_attrs_names)
    #print(male_bias_df.head())
    ##male_relative_gaps = compute_relative_gaps(male_bias_df, gender_attrs_names, "Male")
    #print(male_relative_gaps.head())
    ##plot_table(male_relative_gaps, "Gender")

    #2 Young vs Old Bias Analysis
    age_attrs_name = ["Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
                        "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair", "Brown_Hair",
                        "Bushy_Eyebrows", "Chubby", "High_Cheekbones", 
                        "Narrow_Eyes", "Oval_Face", "Pale_Skin", "Pointy_Nose", 
                        "Rosy_Cheeks", "Smiling", "Straight_Hair", "Wavy_Hair"]
    #UNCOMMENT THESE OUT IF NEED TO OUTPUT
    #THESE ARE THE LINES OF CODE THAT SHOULD BE OUTPUT FOR EACH DEMOGRAPHIC BEING COMPARED
    ##age_bias_df = evaluate_all_attributes_by_group(comparison_df, "Young", age_attrs_name)
    #print(age_bias_df)
    ##age_relative_gaps = compute_relative_gaps(age_bias_df, age_attrs_name, "Young")
    #print(age_relative_gaps)
    ##plot_table(age_relative_gaps, "Age")

    #3 Hair Color Analysis (Black vs Blonde vs Brown)
    hair_attrs_name = ["Arched_Eyebrows", "Attractive", "Bags_Under_Eyes", "Big_Lips", 
                       "Big_Nose", "Bushy_Eyebrows", "Chubby", "Double_Chin", "High_Cheekbones",    
                       "Narrow_Eyes", "Oval_Face", "Pointy_Nose", "Rosy_Cheeks", "Smiling", "Young"]
    black_hair_bias_df = evaluate_all_attributes_by_group(comparison_df, "Black_Hair", hair_attrs_name)
    blond_hair_bias_df = evaluate_all_attributes_by_group(comparison_df, "Blond_Hair", hair_attrs_name)
    brown_hair_bias_df = evaluate_all_attributes_by_group(comparison_df, "Brown_Hair", hair_attrs_name)
    fixed_black_hair_bias_df = black_hair_bias_df.iloc[:, [1,3,5,7,9]]
    fixed_blond_hair_bias_df = blond_hair_bias_df.iloc[:, [1,3,5,7,9]]
    fixed_brown_hair_bias_df = brown_hair_bias_df.iloc[:, [1,3,5,7,9]]
    hair_bias_df = pd.DataFrame()
    hair_bias_df["Black Subset Size"] = fixed_black_hair_bias_df.iloc[:, 0]
    hair_bias_df["Blond Subset Size"] = fixed_blond_hair_bias_df.iloc[:, 0]
    hair_bias_df["Brown Subset Size"] = fixed_brown_hair_bias_df.iloc[:, 0]
    hair_bias_df["Black Accuracy Score"] = fixed_black_hair_bias_df.iloc[:, 1]
    hair_bias_df["Blond Accuracy Score"] = fixed_blond_hair_bias_df.iloc[:, 1]
    hair_bias_df["Brown Accuracy Score"] = fixed_brown_hair_bias_df.iloc[:, 1]
    hair_bias_df["Black Precision Score"] = fixed_black_hair_bias_df.iloc[:, 2]
    hair_bias_df["Blond Precision Score"] = fixed_blond_hair_bias_df.iloc[:, 2]
    hair_bias_df["Brown Precision Score"] = fixed_brown_hair_bias_df.iloc[:, 2]
    hair_bias_df["Black Recall Score"] = fixed_black_hair_bias_df.iloc[:, 3]
    hair_bias_df["Blond Recall Score"] = fixed_blond_hair_bias_df.iloc[:, 3]
    hair_bias_df["Brown Recall Score"] = fixed_brown_hair_bias_df.iloc[:, 3]
    hair_bias_df["Black F1 Score"] = fixed_black_hair_bias_df.iloc[:, 4]
    hair_bias_df["Blond F1 Score"] = fixed_blond_hair_bias_df.iloc[:, 4]
    hair_bias_df["Brown F1 Score"] = fixed_brown_hair_bias_df.iloc[:, 4]
    hair_bias_df = hair_bias_df.T.reset_index()
    hair_bias_df.rename(columns={'index': 'Attribute'}, inplace=True)
    #plot_table(hair_bias_df, "Hair Color")

    #Combination demographics
    #young male vs young female vs old male vs old female
    #Male with black hair vs female with black hair, etc.
    #Young with black hair vs young with blond hair
    #Young with blond hair vs old with blond hair.