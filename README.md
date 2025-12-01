# Facial Recognition Bias Analysis Project

🧠 The Driving Idea: "Measuring Bias in Facial Recognition Models"

We’re not just doing simple classification (like “this is Person A vs. Person B”).

We’re building a bias analysis system that:

1. Uses a face recognition model (self-built),
   
2. Extracts embeddings (numerical representations of faces), and
   
3. Evaluates how fairly it represents different demographic groups — e.g., does it cluster certain ethnicities closer together, or does it misclassify some groups more often?

So we’re still using classification concepts, but at a deeper level — analyzing model behavior and representation bias using real embeddings.

THE OBJECTIVE

We will train a CNN to predict the 40 attributes, where we will input a face image, and the model will output 40 binary attribute probabilities, where there will be a sigmoid activation per attribute. In the end, we want the model to learn rich, interpretable facial embeddings, which are the hidden features that encode attributes. Thereafter, we will perform bias analysis, where we will see if model accuracy differs among demographic groups. For example, we will make comparisons in accuracy between Male vs Female, Young vs Old, different ethnic groups, or even cluster embeddings to see how groups separate naturally. Then, we will perform embedding extraction, where we will take the penultimate layer of our CNN (before the classifier layer) in order to obtain a high-dimensional embedding vector for each face. These embeddings capture facial features learned from attributes, can be visualized with UMAP or t-SNE, and can serve as input to clustering or recognition models. We will then cluster faces based on similar visual traits, which is an unsupervised learning task using algorithms like KMeans or UMAP + HDBSCAN. This will allow us to visualize clusters to see whether people with similar attributes end up grouped together or not. Finally, we aim to fine-tune the attribute trained CNN for identity recogntion, where we will replace the 40 attribute output layer with a softmax layer over identity labels from identity_CelebA.csv, freeze earlier convolutional layers, and train on a subset of identities. This leverages transfer learning, where we use the facial features learned from attribute prediction to speed up and stabilize identity recognition.

———————————————————————————————————————————————————————

PROJECT: Bias in Facial Attribute Detection Using CNNs Trained from Scratch (CelebA Dataset)

Stage 1: Dataset Exploration and Understanding

Objective

We will be using the CelebA dataset, so we must understand its structure, and what each annotation means before building models.

Explanation

CelebA is a large-scale face dataset containing:

• 202,599 images of 10,177 identities

• Each image is annotated with 40 binary facial attributes (e.g., “Smiling,” “Male,” “Wearing_Hat”)

• Images are cropped and aligned to center the face — so no additional alignment is required

We will primarily use:

• The images as features for training our CNN

• The 40 binary facial attributes as labels for training our CNN

There also exists the following files:

• img_align_celeba/, which is a folder containing ~200k cropped and aligned face images.

• list_attr_celeba.csv file that contains 40 attribute labels per image.

• list_bbox_celeba.csv, which is a file that contains bounding box coordinates (x,y,w,h) for each face.

• list_landmarks_align_celeba.csv, which is a file that contains coordinates for 5 key facial landmarks (eyes, nose, mouth corners).

• identity_CelebA.csv, which is a file that maps each image to a person ID (for recogntion tasks).

- Each image is labeled with 40 binary attributes, indicating the presence (+1) or absence (-1) of that trait.
The 40 attributes are 5_o_Clock_Shadow, Arched_Eyebrows, Attractive, Bags_Under_Eyes, Bald,
Bangs, Big_Lips, Big_Nose, Black_Hair, Blond_Hair, Blurry, Brown_Hair,
Bushy_Eyebrows, Chubby, Double_Chin, Eyeglasses, Goatee, Gray_Hair,
Heavy_Makeup, High_Cheekbones, Male, Mouth_Slightly_Open, Mustache,
Narrow_Eyes, No_Beard, Oval_Face, Pale_Skin, Pointy_Nose, Receding_Hairline,
Rosy_Cheeks, Sideburns, Smiling, Straight_Hair, Wavy_Hair, Wearing_Earrings,
Wearing_Hat, Wearing_Lipstick, Wearing_Necklace, Wearing_Necktie, Young

This dataset also contains demographic imbalance (e.g., more “Male” than “Female,” or certain races being overrepresented), which forms the basis for bias analysis later.

Purpose

Understanding the data distribution is essential to:

• Detect demographic imbalances early

• Choose which attributes to analyze (e.g., gender, smiling, eyeglasses)

• Design proper train/validation/test splits to avoid information leakage

Stage 2: Data Preprocessing and Preparation

Objective

Load and preprocess CelebA images efficiently, ensuring your CNN receives clean, normalized data.

Explanation

Although CelebA images are aligned, you’ll still need to:

• Resize all images to a consistent input size (e.g., 128×128)

• Normalize pixel values (0–1 or mean-std normalization)

• Split data into training, validation, and test sets (e.g., 80/10/10)

Implement a PyTorch Dataset class to handle loading and transforming:

Purpose

Preprocessing ensures consistency and scalability, allowing your model to train efficiently without being affected by raw data variance.

Output

• A ready-to-use PyTorch DataLoader

• Train/Val/Test splits stored for reproducibility

Stage 3: Model Design – CNN for Facial Attribute Detection

Objective

Design a custom convolutional neural network (CNN) that can detect multiple facial attributes simultaneously.

Explanation

Since each image can have several attributes (e.g., “Smiling” and “Male”), this is a multi-label classification problem. We’ll build a CNN from scratch, not using any pretrained weights.

Loss Function:

nn.BCEWithLogitsLoss() (Binary Cross-Entropy Loss) is used since each attribute is an independent binary label.

Optimizer:

Adam with learning rate scheduling.

Purpose

This stage defines the core learning architecture that will extract facial features and predict multiple attributes.

Output

• CNN model capable of predicting all chosen facial attributes

• Training/validation loss and accuracy curves after running the model

Stage 4: Model Training and Evaluation

Objective

Train your CNN model and evaluate its performance across attributes and demographic groups.

Explanation

• Train for several epochs (5–20 depending on convergence)

• Monitor loss, accuracy, and per-attribute performance

• Evaluate on the test set using metrics like:

Accuracy

Precision/Recall/F1 per attribute

ROC-AUC per attribute

Use the training logs to detect overfitting (training loss ↓ but validation loss ↑).

You can also compute per-group metrics:

• Male vs. Female accuracy on “Smiling”

• Light-skinned vs. dark-skinned accuracy on “Wearing Hat”

These comparisons quantify early forms of representation bias.

Purpose

Evaluating both per-attribute and per-group performance helps identify bias patterns (e.g., model predicting “Smiling” more accurately for women).

Output

• Training/validation plots

• Confusion matrices or ROC curves per attribute

• Bias comparison tables

Stage 5: Feature Embedding Extraction and Analysis

Objective

Analyze what your CNN has learned by visualizing its internal feature space.

Explanation

You’ll extract the feature vectors from your CNN’s penultimate layer (before the output).

Each feature vector represents how the model encodes a face.

Then, use dimensionality reduction methods such as:

• t-SNE or UMAP to project 256-D embeddings into 2D

• Color the points by gender or race labels

If embeddings cluster by demographic (e.g., all male faces close together), your model encodes demographic bias internally.

Purpose

Reveals structural bias — not just in outputs, but in how faces are represented in latent space.

Output

• 2D scatter plots of embeddings

• Clustering analysis showing bias patterns

Stage 6: Bias Quantification

Objective

Systematically measure bias in your model’s predictions using fairness metrics.

Explanation

Compute fairness metrics across demographic subgroups:

• Statistical Parity Difference:

( P(\hat{Y}=1 | A=a) - P(\hat{Y}=1 | A=b) )

• Equal Opportunity Difference:

( TPR_a - TPR_b )

• Disparate Impact Ratio:

( P(\hat{Y}=1 | A=a) / P(\hat{Y}=1 | A=b) )

Example:

If “Smiling” is predicted correctly 85% for females and 70% for males,
→ Equal Opportunity Difference = 0.15 (indicating bias).

Purpose

Provides quantitative proof of bias magnitude, moving beyond visual analysis.

Output

• Fairness metric tables per attribute

• Graphs showing disparities across demographic lines

Stage 7: Bias Mitigation and Model Retraining

Objective

Implement methods to reduce bias and compare pre- and post-mitigation results.

Explanation

You can apply:

• Data balancing: equalize male/female samples for training

• Reweighting loss: apply class weights inversely proportional to group frequency

• Dropout or regularization: improve generalization, reducing overfitting to dominant groups

Retrain your CNN under these conditions and compare bias metrics again.

Purpose

Demonstrates control over fairness — not just identifying bias, but actively addressing it.

Output

• Retrained model with improved fairness metrics

• Before/after comparison tables

Stage 8: Results Interpretation and Visualization

Objective

Present your findings in an interpretable and research-quality format.

Explanation

Summarize:

• Overall accuracy and per-group disparities

• Embedding plots before/after mitigation

• Fairness metric changes

• Discussion of causes (data imbalance, feature learning tendencies)

Visualizations to include:

• Attribute accuracy bar plots per group

• Embedding space scatter plots

• Line charts comparing fairness metrics pre/post mitigation

Purpose

Transforms raw numerical results into meaningful insights that highlight representation bias in learned models.

Output

• Final report (notebook + PDF)

• Figures for presentation or poster

• Key takeaway: “Our model learned to associate smiling more strongly with women — illustrating implicit gender bias in visual features.”

Starting the project, I downloaded the CelebA dataset using kagglehub. The first thing I did was to read in the list_eval_partition.csv as a dataframe so that I would have each image in the dataset matched with an image_id and its corresponding partition (training, validation, or test set). Thereafter, I created an attributes dataframe that read in the list_attr_celeba.csv file so that I could have each image in the dataset matched with its index and 40 labels. I made sure to rename the index column of the attributes dataframe to image_id so that it will match the indexing of the partitions dataframe. This allowed me to merge both the attributes dataframe and the partitions dataframe based on matching image_id values, thus creating an overall dataframe called df that holds each image’s image_id, its corresponding attributes, and its corresponding partition. Also, I made sure to change the label values of the 40 attributes from -1 and 1 to 0 and 1 so that it is in one hot encoding format. Finally, I split the df dataframe into its corresponding partitions, which was done by subsetting the dataframe based on its partition value. 

The next stage of the project was to create a dataset class in order to handle loading and transforming. In this dataset class, I implemented the three required functions of _init_(), _len_(), and _getitem_(). I made sure that in the _getitem_() function, it returns the desired features and labels in tensor format. Note that during the initialization of the dataset instance, which is done during the _init_(), we can set the transformations that we want to apply to the features and labels, and these transformations are carried out when the instance is outputted from the _getitem_() function. The transformations for the train and validation sets varied, but in general, I made sure to resize the input feature and normalize its values. With the dataset class completed, I was able to create datasets for the train, validation, and test sets using their corresponding dataframes that were obtained based on the set partitions. As for the dataloaders, I used the general DataLoader() function to take care of batching, shuffling, and providing these samples to the model during training and evaluation. I set the batch size for the dataloaders of all partitioned datasets to 64, I set the shuffle parameter to True, and I set the number of workers (number of CPU processes to load data in parallel) to 2. 

The 3rd stage of the project was to create a custom convolutional neural network that can detect multiple facial attributes simultaneously. Since each image can have several attributes (e.g., “Smiling” and “Male”), this is a multi-label classification problem. CNNs follow a feature extraction then classification pattern. The Feature extractor aspect comes in the form of convolutional blocks, which helps to extract spatial patterns such as edges, textures, shapes, etc. To that end, we established the following order of layers in each convolutional block: Conv2d to learn filters that detect local features, BatchNorm2d to stablilize training and normalize feature maps, ReLU to introduce non-linearity so that the model can learn complex patterns, and MaxPool2d for downsampling (reduce spatial size) and making computations cheaper and capturing more abstract features. I implemented three of these convolutional blocks, where each block increases channel depth while reducing spatial dimensions. Once the model extracted meaningful features, I implemented the classifier consisting of fully connected layers in order to make predictions. This process involves flattening the input, putting it through a linear layer to learn high level relationships between features, putting it through a dropout layer to reduce overfitting (by randomly dropping neurons during training), putting it through one more linear layer, and finally obtaining the output that maps to our desired number of classes. The structure of all these layers are established in the _init_() function, but it is carried out using the forward() method, where each of these convolutional blocks, flattening, fully connected layers, and dropouts are called.

With the custom CNN established, we can create an instance of this CNN and set it equal to “model”. Now, we can begin training the model using the training dataloader. I ran the training phase through 5 iterations, and in each iteration, I inputted each instance into the model and obtained the loss (using Binary Cross Entropy since each attribute is an independent binary label) that resulted between the predicted outputs and the actual labels. With the loss value calculated from each instance, I performed backpropagation to refine the weights of the model and used an Adam optimizer to implement changes to the weights. By the end of the iteration, I would use the total loss from the entire iteration to compute the average training loss. After this training phase, I would run the trained model through the validation phase, where I turned off the model’s automatic gradient tracking and ran it through all the instances of the validation dataloader. Just like what was done in the training phase, I ran each validation instance through the model and computed its loss (using Binary Cross Entropy) between the predicted outputs and the actual labels. Once the for loop ran through each instance of the validation dataloader, I would compute the average validation loss that was accumulated for that specific iteration. This means that we would run through the 5 total iterations of the training phase and the validation phase.

Model Training and Validation Results

1. First Try

When training the full model, I used Google Colab since my Mac’s processing power was not strong enough, and Google Colab provides the T4 GPU that will allow me to run my code much quicker. The training results are as follows:

Epoch [1/5], Loss: 0.2775

Validation Loss: 0.2409

Epoch [2/5], Loss: 0.2429

Validation Loss: 0.2289

Epoch [3/5], Loss: 0.2338

Validation Loss: 0.2306

Epoch [4/5], Loss: 0.2281

Validation Loss: 0.2217

Epoch [5/5], Loss: 0.2239

Validation Loss: 0.2332

Observations:

Looking at the results, I noticed that the training loss was decreasing after each epoch, but the validation loss was actually altering between increasing and decreasing. This shows clear signs of overfitting, where the model is memorizing the training data instead of learning generalizable patterns. 

Fixes:

To fix this, I made a few changes to the code. The first thing I changed was the use of weight decay in the Adam optimizer. By setting the weight_decay parameter to 1e-5, I introduced L2 regularization (ridge regression) to the model so that a penalty term based on the square of the model’s weights would be used to punish large model weights. Another thing that I added was a learning rate scheduler (through ReduceLROnPlateau()) that automatically lowers the learning rate when validation loss stagnates. In addition, I used early stopping to stop training when validation loss stops improving. This ensures that I keep the model with the lowest training and validation loss possible, before it could worsen in performance. Lastly, I added a RandomRotation() transformation in the train_transforms so that it would increase variability and improve generalization. 

In the custom_nn.py file, I added Dropout layers inside each convolutional block that would progressively increase in strength (0.1 to 0.3). Also, I increased the strength of the Dropout() function after the 3 convolutional blocks to 0.5. In the forward() function, I added a relu() layer after the first fully connected layer in order to introduce non-linearity to the model.

With these changes in place, I retrained the model and analyzed its results, but this time with 20 epochs:

2. Second Try, but on a new account where I ran it for the first time.

Epoch [1/20], Loss: 0.3277

Validation Loss: 0.2702

Epoch [2/20], Loss: 0.2836

Validation Loss: 0.2520

Epoch [3/20], Loss: 0.2726

Validation Loss: 0.2428

Epoch [4/20], Loss: 0.2666

Validation Loss: 0.2371

Epoch [5/20], Loss: 0.2620

Validation Loss: 0.2337

Epoch [6/20], Loss: 0.2586

Validation Loss: 0.2313

Epoch [7/20], Loss: 0.2560

Validation Loss: 0.2277

Epoch [8/20], Loss: 0.2536

Validation Loss: 0.2260

Epoch [9/20], Loss: 0.2516

Validation Loss: 0.2248

Epoch [10/20], Loss: 0.2499

Validation Loss: 0.2228

Epoch [11/20], Loss: 0.2486

Validation Loss: 0.2222

Epoch [12/20], Loss: 0.2471

Validation Loss: 0.2201

Epoch [13/20], Loss: 0.2457

Validation Loss: 0.2182

Epoch [14/20], Loss: 0.2445

Validation Loss: 0.2178

Epoch [15/20], Loss: 0.2432

Validation Loss: 0.2183

Epoch [16/20], Loss: 0.2426

Validation Loss: 0.2183

Epoch [17/20], Loss: 0.2417

Validation Loss: 0.2186

Epoch [18/20], Loss: 0.2407

Validation Loss: 0.2156

Epoch [19/20], Loss: 0.2400

Validation Loss: 0.2162

Epoch [20/20], Loss: 0.2392

Validation Loss: 0.2170

Observations:

Based on the results from the training and validation losses, we see that both decrease steadily. The validation loss does not diverge, thus meaning that there is no overfitting present in the model. However, around the 18th to 20th epoch, the validation loss plateaus, thus indicating a good convergence point. Overall, this shows that the model is learning general features that transfer well to unseen validation data, and that the current model is ready for final testing and per attribute evaluation.

Testing on the test dataloader:

Test Loss: 0.2228

After saving the best model, I tested the saved model on the test dataloader to see how the model would perform on unseen data. By turning off automatic gradient storage, the model obtained a test loss of 0.2228, which shows that it performed relatively well compared to the training and validation loss. 

Flattened Accuracy: 0.90020413

The flattened accuracy computes the score by treating every label for every sample as its own independent true/false prediction. This gives a sense of the model’s overall correctness rate, not per sample. However, in this case, it is not a good measure since the dataset has class imbalance, so the high accuracy rate is most likely due to the fact that many of the facial attributes are rare to come across, so they have a high proportion of negative labels (0). Therefore, if the facial attribute is 90% filled with 0’s, then the model could simply make 0 predictions for all cases and get a 90% accuracy score. Thus, this shows that it is not a good metric to go by.

Macro F1: 0.612870891644451

The Macro F1 computes a score that treats each of the 40 labels equally, regardless of frequency. Macro F1 is a good diagnostic number that exposes weak labels. Labels that are rare or poorly predicted will drag the average down, especially if the model struggles on rare positive examples.

Micro F1: 0.7658561668992875

The Micro F1 gives a single score that balances how often the model makes correct positive predictions (precision) and how often it finds all the positives (recall), aggregated across all 40 attributes. It naturally handles imbalanced labels by weighting them according to their frequency. Since each facial attribute has its own imbalance, it will be able to reflect the model’s true overall performance on the test set. This is better than using the Macro F1 score since Macro F1 treats all 40 labels equally, even if some are much rarer to come across. Micro F1 rewards correct positive and negative predictions, and it does not let hard labels dominate the score.

---------------------------------------------------------------------------------------------------------

Testing on per-attribute and per-group instances

Now that we have tested the model on the test dataloader, we can now dive into the main focus of the project: detecting biases in attribute detection as a result of differences in race, gender, etc. In order to do so, I must load each instance in the test set through the dataloader (with shuffle = False to ensure that it all comes in the same order). I would run each instance through the best model version to obtain a list of logit outputs, where each instance will have a list of 40 logits (each representing the model’s confidence in classification for the specific attribute). Then, this list of logits will be put through a sigmoid function to obtain a probabibility between 0 to 1 to show how likely that the attribute is found in the image. Based on this probability, it will assign a 0 or 1 prediction depending on if the value is over or under the 0.5 threshold. This will be done for each instance in the batch, and we will go through all batches until the dataset is fully completed. Once finished, we will take these lists of probabilities, predictions, and true labels and form a tensor for each. Using the true label and prediction tensors, I created a dictionary that maps a pair of key-value pairs (one representing the true label version of the attribute and the other representing the prediction label version of the attribute) for each attribute, where each pair of columns will contain the true and predicted labels for all test instances. Finally, I converted this dictionary into a data frame containing 80 columns, where each consecutive pair contains the true and predicted labels for all test instances, side by side.

Now that I have this dataframe of each instance’s true label and prediction for each attribute, I can create groupings that meet my desired conditions for comparison, and use performance metrics to analyze bias. This is because we are trying to see if the best model performs equally well across different groups. This means that if we selected a specific demographic split, would the model perform similarly well when classifying/detecting various attributes between the two demographic groups? If the model were to perform better when classifying a specific facial attribute for group A, then that would indicate demographic bias in either the training data (data imbalance) or model behavior (biased patterns have been learned). Therefore, we must quantify this imbalance by computing these performance metrics for each demographic group comparison that we have. The performance metrics that we will be using to analyze bias among the various groups stated above include the following:

1. Accuracy - Group-level imbalance in correctness

We compute accuracy as the number of correct predictions divided by the total number of samples. This tells us the overall correctness, and it helps showcase bias since if one demographic group has much higher accuracy in one binary attribute (e.g. “smiling”), that could mean that the model might be underperforming or underrepresenting the other group. However, this may be limited in that it can hide biases if one class makes up the majority of the data. For example, if 95% of the samples are “not smiling”, then the model can get high accuracy just by always predicting 0.

2. Precision - Whether the model overpredicts for one group
   
Precision is computed as the number of true positives (instances that are correctly marked as positive) over the sum of true positives and false positives (instances that are incorrectly marked as positive). This means that we are only looking at the positive classifications, and we are checking to see how many of these positive classifications are actually correct. A high precision means that the model makes fewer false alarms, or that when the model predicts positive, it is usually correct. Meanwhile, a low precision means that the model incorrectly predicts positive very often. This helps to signify bias since if precision is higher for a specific demographic group, that means the model is more confidently correct when predicting positive cases for that demographic group.

4. Recall (Sensitivity) - Whether the model under-predicts for one group
   
Recall is computed as the number of true positives (instances that are correctly marked as positive) over the sum of true positives and false negatives (instances that are incorrectly marked as negative). This means that out of all the positive cases, how many did the model correctly predict? A high recall means that the model misses fewer positives, while a low recall means that the model often fails to detect positives. This helps to signify bias since if bias is low for a specific demographic group when predicting a given facial attribute, then that means the model often fails to detect that facial attribute for the given demographic group (under-recognition bias).

5. F1 Score - Overall fairness in detection performance

F1 is the harmonic mean of precision and recall, and it is computed as the following equation: F1 = 2((precision*recall)/(precision+recall)). This helps to balance false positives and false negatives, and it can signify bias since it gives a single measure of a group’s balanced performance. For example, if demographic group A has a higher F1 score than demographic group B when classifying a specific facial attribute, then the model is systematically better at identifying the attribute in demographic A faces, thus showing strong signs of bias.

Just by obtaining these performance metrics, we can get an understanding of how the model performs for each demographic split when classifying each of the 40 facial attributes. We can establish a scale that allows us to gauge whether or not there is bias among the different demographic groups. The scale will be based upon metric gaps between demographic groups for each facial attribute, which is calculated as the difference in each performance metric between group A and group B for each facial attribute. For example, for the gender-based demographic split, we analyze the model’s performance when classifying smiling and compute the difference in accuracy, precision, recall, and F1 between the Male group and the Female group.

Accuracy Metric Gap

A metric gap in accuracy indicates a difference in the ability to correctly classify the facial attribute between demographic groups. 

Generally, we have the following scale of accuracy differences and their meanings:

High positive gap: The model is more accurate for males than females → potential bias favoring males.

High negative gap: The model is more accurate for females than males → bias favoring females.

Low gap (near 0): The model’s accuracy is balanced across genders.

Meanwhile for relative accuracy, we can interpret the relative accuracy values as follows:

This expresses the size of the accuracy gap relative to the overall performance.

• A relative gap near 0 means the gender difference is small compared to the model’s overall accuracy.

• A relative gap > 0.10 (10%) often indicates noticeable bias even if absolute values look close.

A high relative accuracy means one gender’s accuracy is much higher than the other — showing that the model is more reliable for that gender overall.

A low relative accuracy means the model performs similarly for both genders in correctly identifying the attribute.

Ex. If males have 80% accuracy and females 60%, the relative accuracy gap ≈ 28.6%. → large bias favoring males.

Precision (how many predicted positives are correct) Metric Gap

A metric gap in precision indicates that the model is more likely to produce false positives for one demographic group (the one with the smaller precision) than the other group (the one with the larger precision). Precision metric gaps can be interpreted as a difference in the model’s trustworthiness when it predicts “positive”. Generally, we have the following scale of precision differences and their meanings:

High positive gap: The model’s positive predictions are more accurate for males → it makes more false positives for females.

High negative gap: More false positives for males.

Small gap: The model’s confidence in its predictions is balanced across genders.

Meanwhile for relative precision, we can interpret the relative precision values as follows:

Relative precision measures how much more confident and correct the model’s positive predictions are for one gender compared to the other.

A high relative precision means that when the model predicts “yes” (e.g., “arched eyebrows”), it’s right much more often for one gender.

Large relative precision → model’s trustworthiness of positive predictions differs sharply between genders.

A low relative precision indicates balanced confidence across genders.

Ex. If precision for males = 0.90 and for females = 0.70 → relative precision ≈ 25%. The model’s correct positive predictions favor males.

Recall (how many true positives are captured) Metric Gap

A metric gap in recall indicates that the model is more likely to miss positives for one group (the one with the smaller recall) than the other group (the one with the larger recall). Recall metric gaps can be interpreted as a difference in the model’s ability to detect true positives. Generally, we have the following scale of recall differences and their meanings:

High positive gap: The model finds more male positives — misses more females that have the attribute.

High negative gap: The model misses more males.

Small gap: Balanced ability to detect the attribute for both genders.

Meanwhile, for relative recall, we can interpret the relative recall values as follows:

Relative recall measures the imbalance in how sensitive the model is in detecting positives for each gender (i.e., how often true positives are correctly captured).

A high relative recall means one gender’s true cases are much more likely to be detected — indicating possible representation bias or sensitivity bias.

High relative recall gap → imbalance in how often true instances are detected.

A low relative recall means the model detects both genders’ positives at similar rates.

Ex. If recall for females = 0.85 and for males = 0.50 → relative recall ≈ 52.9%. Model detects females’ positives far better.

F1 Metric Gap

A metric gap in F1 indicates a combined signal of precision and recall disparity. Large gaps in F1 scores mean systematic predictive inequality. F1 gaps are often used as the most comprehensive fairness indicator, since they account for both how many predictions are right (precision) and how many true instances are found (recall).

Generally, we have the following scale of recall differences and their meanings:

High positive gap: Model has better overall detection quality for males.

High negative gap: Better for females.

Low gap: Balanced trade-off between false positives and false negatives across genders.

Meanwhile for relative F1, we can interpret the values as follows:

Relative F1 captures overall detection balance between genders.

A high relative F1 indicates strong overall bias — the model performs significantly better on one gender when both confidence and sensitivity are considered.

A low relative F1 means the model has balanced performance across genders.

Ex. If F1_male = 0.80, F1_female = 0.60 → relative F1 ≈ 28.6%. Indicates notable bias favoring males.

---------------------------------------------------------------------------------------------------------

Comparison Phase 1 - Individual Binary Demographic Groups

To proceed, I will first establish the different groups that we will be studying, and based on these groups, I will split the test set into those that have the specific attribute vs those that don’t have the specific attribute. Note that for the first comparison phase, I will only be comparing facial attributes that are shared among both demographic groups.

Demographic Group 1 - Gender

The first demographic group that we will be evaluating will be gender (Male vs Female), and the facial attributes that I will be analyzing include the following attributes: "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
"Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair", "Brown_Hair",
"Bushy_Eyebrows", "Chubby", "Double_Chin", "Eyeglasses", "Gray_Hair",
"High_Cheekbones", "Mouth_Slightly_Open", "Narrow_Eyes", "No_Beard", "Oval_Face", "Pale_Skin", "Pointy_Nose", "Smiling", "Straight_Hair", "Wavy_Hair", "Wearing_Hat", and "Young”.

Results:

When computing the performance metrics between male and female instances, it is important to note that due to the higher amount of female instances in the CelebA dataset (12247 females vs 7715 males), it causes the model to be more accustomed to female faces during training. As a result, it learns features that generalize better for females, which could imply that the model is more accurate when it comes to classifying facial attributes that are often found on females. This is reflected in the two way bar graphs below, where the first one represents the accuracy gaps for each facial attribute, while the second one represents the F1 gaps for each facial attribute. Also, when computing the metric gaps between the two demographic groups, the differences for some of the facial attributes were extreme. As a result, I computed relative gaps instead of absolute gaps in order to adjust for scale. This led to the results shown in the third image below. Note that if the metric gaps are positive, that means the Male instances had a higher score in that performance metric, and if the gap is negative, then the Female instances had a higher score in that performance metric.

***Note that we will only be looking at the facial attributes that have significant relative scores and performance metric gaps.

Arched Eyebrows: Looking at the accuracy gap for arched eyebrows, we see that it has a difference of 0.242, which is one of the highest accuracy differentials between Males and Females. This could imply that the model has a potential bias that favors males and leads to more correct male predictions. As a result, the model consequently has a high relative accuracy of 29.3%, thus showing that the model tends to correctly predict arched eyebrows on Males more often than on Females. As for the precision gap of 0.023, it is relatively small with some favoring towards the Males, which means that the model’s confidence in its predictions is balanced across genders. However, this is countered by the high negative recall gap of -0.564, which means that the model misses more males that have arched eyebrows than females. This indicates the model under detects arched eyebrows in males — a sensitivity bias that reduces recall and overall F1 performance. As a result, it leads to a relative recall of 1.745, which represents an imbalance in how often true instances are detected among the two genders. As for the F1 gap of -0.558, it shows that the model has better overall detection quality for females than males, and with the relative F1 of 1.563, this shows major indication of bias when predicting this facial attribute among males and females. This is somewhat problematic since we are initially given that the model predicts arched eyebrows more accurately on males due to the highly positive accuracy rate. However, the narrative is reversed when we analyze metrics like the recall and F1 score, both of which support the fact that the model is better at detecting this feature in females than males. This discrepancy likely arises because the model correctly classifies most males as not having arched eyebrows, boosting accuracy, but fails to detect males who actually do, lowering recall and F1.

Attractive: The model’s performance when detecting the Attractive facial attribute shows an accuracy gap of 0.039, slightly favoring males, with a relative accuracy of 0.048. This small difference indicates that the model performs almost equally well in overall accuracy when predicting attractiveness for both male and female images. In other words, both groups are being classified at roughly the same correctness rate, meaning no strong evidence of bias in terms of general accuracy.
Looking at the precision metric, the model shows a gap of -0.133 and a relative precision of 0.18. This means that, out of all the positive predictions made, the model was slightly more accurate when predicting attractiveness in females. However, since the gap is small and the relative precision is not extreme, it suggests that the model’s confidence in its positive predictions is consistent across genders.
The recall metric, however, shows a more noticeable difference, with a recall gap of -0.241 and a relative recall of 0.306. This implies that the model detects attractive features more often in females than in males. The negative gap shows a bias toward female images, as the model is more sensitive to identifying the feature in that demographic. Finally, the F1 metric (gap of -0.184 and relative F1 of 0.241) combines both precision and recall, revealing a moderate performance advantage for females. The slightly higher F1 for females suggests that, overall, the model does a better job detecting attractiveness in women, likely due to stronger representation or clearer visual cues in the dataset. Although the bias is not severe, the consistency across recall and F1 indicates mild but meaningful bias favoring females.

Bags Under Eyes: For the Bags Under Eyes attribute, the model shows an accuracy gap of -0.18 with a relative accuracy of 0.222, indicating that it performs better on female images overall. This suggests a moderate accuracy imbalance, as the model tends to classify this feature more correctly for females.
When examining precision, the model shows a small gap of 0.095, meaning its confidence in positive predictions is roughly similar between genders. This implies that once the model decides an image has “bags under eyes,” it’s equally likely to be correct regardless of gender. However, recall tells a different story. With a recall gap of 0.355 and a relatively high relative recall, the model detects this feature more frequently in males than in females. This means that when the feature is actually present, the model is better at recognizing it in male images. The discrepancy between recall and accuracy could be due to the model misclassifying subtle features more often in females. Finally, the F1 metric (gap 0.296, relative F1 0.676) shows that the model’s overall detection quality — a balance between precision and recall — is noticeably better for males. The combination of higher recall and higher F1 on male images suggests a bias toward the male demographic when detecting this attribute, possibly because the visual cues associated with this feature are more pronounced or consistently represented in male images.

Big Lips: The Big Lips attribute presents an accuracy gap of 0.196 and a relative accuracy of 0.272, indicating that the model is significantly more accurate when classifying male images. This points to a moderate bias favoring the male demographic in general accuracy. Precision remains balanced across groups, suggesting the model’s confidence in positive predictions is consistent between genders. However, the recall metric shows a more substantial gap of 0.304 and a high relative recall of 1.268, indicating that the model detects this attribute more effectively in males. The large relative recall can be explained by both demographic groups performing poorly in recall overall — meaning that even a moderate difference between groups gets magnified due to the low base scores. The F1 metric (gap 0.275, relative F1 1.149) supports this finding: the model’s overall detection quality is somewhat better for males, but the high relative F1 suggests that performance was generally poor across both demographics. In short, while the model detects the feature more reliably in males, its overall performance in recognizing “big lips” is weak, inflating the relative difference. This could reflect that lip size may vary subtly in the dataset, leading the model to rely on gendered cues that are more visually apparent in males.

Big Nose: For the Big Nose attribute, the model shows an accuracy gap of -0.196 and a relative accuracy of 0.246, meaning that the model is more accurate when detecting this attribute in females. Precision shows a small gap, which means that once the model predicts the presence of a big nose, its confidence is fairly even across both genders. However, recall shows a striking difference, with a gap of 0.456 and a relative recall of 1.126. This demonstrates that the model detects this feature much more often in males, while frequently missing true cases in females. Since both groups may have moderately low recall scores, the relative recall is amplified, showing that one demographic is being under-detected compared to the other. The F1 gap of 0.351 reinforces this imbalance, indicating that the model’s overall detection quality is considerably better for males. Together, these metrics show that while the model classifies females slightly more accurately in general, it is much more sensitive to detecting the feature in males — possibly because male noses tend to be larger and more defined, which could make the feature easier for the model to recognize. This suggests a gender bias toward males in recall and detection quality.

Bushy Eyebrows: The Bushy Eyebrows attribute shows an accuracy gap of -0.058, reflecting similar accuracy levels for both genders. Likewise, the precision gap of 0.053 indicates balanced confidence in positive predictions. However, the recall gap of 0.502 and relative recall of 1.181 stand out significantly. This large recall difference shows that the model detects bushy eyebrows far more effectively in males, missing many true positives in female images. The high relative recall is heavily influenced by this large gap — the model performs much worse for one demographic (females), which amplifies the relative metric. Similarly, the F1 gap of 0.443 and relative F1 of 0.882 confirm that the model’s overall detection quality is much stronger for males. The model likely associates bushy eyebrows more strongly with male facial structures, which aligns with natural visual distinctions. Therefore, both the size of the recall and F1 gaps, combined with the underlying visual cue differences, indicate a strong bias toward the male demographic when detecting this feature.

Chubby: For the Chubby attribute, the model shows an accuracy gap of -0.094, indicating that it performs almost equally well for both genders in overall classification. This small difference suggests that the model is balanced in recognizing chubby versus non-chubby faces across demographics.
However, when looking at the precision metric, the model shows a gap of 0.174 and a relative precision of 0.357, meaning that out of all positive predictions made, the model is noticeably more accurate when identifying chubby features in males than in females. This points to a mild bias where the model’s confidence and correctness in positive predictions favor male images. The recall metric presents a more pronounced difference, with a recall gap of 0.304 and a relative recall of 1.849. This indicates that when the chubby attribute is present, the model detects it far more often in males. The high relative recall also implies that both groups likely have low recall performance, which amplifies the relative difference — meaning the model performs poorly for both but especially struggles with female images. Finally, the F1 gap of 0.384 and relative F1 of 1.777 reveal that the model’s overall detection quality is substantially higher for males. The strong imbalance across recall and F1 suggests a clear gender bias favoring males, which may stem from stronger visual cues or more consistent examples of this attribute in male training data.

Double Chin: For the Double Chin attribute, the model displays a marginal accuracy gap, showing that it performs similarly for both male and female images in overall classification. This indicates that the model’s general correctness is not strongly biased toward either gender. Examining precision, the model exhibits a gap of 0.116 and a relative precision of 0.208, meaning that when predicting double chins, the model is somewhat more accurate for male images. Although this difference is moderate, it shows that the model’s confidence in positive predictions slightly favors males. The recall gap of 0.316 and relative recall of 1.755 reveal a stronger imbalance. This means that when the feature is actually present, the model detects it much more often in male images. The high relative recall also suggests that both groups likely have low recall values overall, exaggerating the relative difference. Finally, the F1 gap of 0.395 and relative F1 of 1.647 indicate that the model’s overall detection quality for this feature is significantly better in males. This consistent pattern across metrics shows a clear bias toward the male demographic, likely due to more defined or frequent visual representations of this feature among male samples.

Gray Hair: When predicting the Gray Hair attribute, the model shows small gaps in both accuracy and precision, meaning it performs nearly equally well when classifying and making positive predictions across genders. This suggests no strong bias in general classification or prediction confidence.
However, recall reveals a larger discrepancy, with a recall gap of 0.459 and a relative recall of 0.838, showing that the model detects gray hair much more effectively in males. This likely occurs because gray hair in male faces may be more visually distinct (e.g., shorter hairstyles or less obstruction).
The F1 gap of 0.266 and relative F1 of 0.46 confirm that overall detection quality is moderately higher for males. Unlike some other attributes, the relative recall here is not inflated due to low performance; instead, it reflects a genuine difference in how well the model recognizes gray hair in male versus female faces. Overall, these results indicate that while the model is balanced in accuracy and precision, its sensitivity to detecting gray hair is skewed toward males — possibly due to data imbalance or stronger visual cues in the male subset.

Oval Face: For the Oval Face attribute, the model performs similarly for both genders in terms of accuracy and precision, showing that it classifies and makes positive predictions at nearly equal rates across demographics. This indicates that the model’s general ability to detect oval face shapes is fairly balanced. However, the recall gap of -0.29 and relative recall of 1.506 suggest that the model detects oval faces much more frequently in females. The large relative recall may be partially influenced by low recall performance across both groups, making the difference appear more significant than it actually is. The F1 gap of -0.361 and relative F1 of 1.343 confirm that overall detection quality is noticeably better for females. This aligns logically with the dataset, as oval face shapes may appear more prominently or consistently in female samples. Together, these metrics indicate that while the model performs evenly in accuracy and precision, it is biased toward detecting this facial structure in females, likely due to visual or representational imbalances in the training data.

Pointy Nose: For the Pointy Nose attribute, the model exhibits a moderate accuracy gap of 0.135 and a relative accuracy of 0.175, suggesting a slight advantage for males in general classification accuracy. The precision gap, however, remains small, indicating that the model’s confidence in its positive predictions is similar across genders. The recall metric, with a gap of -0.341 and relative recall of 1.878, shows a major performance difference favoring females — the model detects pointy noses much more effectively in female images. The extremely high relative recall likely results from low recall values for both groups, amplifying the relative difference and making the bias appear stronger. The F1 gap of -0.44 and relative F1 of 1.82 confirm that the model’s overall detection quality is substantially better for females. This bias direction makes logical sense, as the visual cue of a pointy nose may be more distinct or consistently represented in female images. Overall, the model demonstrates a strong gender bias favoring females in detecting this feature, driven mainly by large recall and F1 disparities.

Wavy Hair: For the Wavy Hair attribute, the model shows marginal differences in both accuracy and precision, indicating that it performs almost equally well across genders in general classification and positive prediction confidence. This suggests that the model does not strongly favor one group in these two metrics. However, the recall gap of -0.562 and relative recall of 1.172 reveal that the model detects this feature far more effectively in female images. The high relative recall, coupled with the large negative gap, indicates that the model struggles particularly with male samples rather than both groups performing poorly. This is supported by the F1 gap of -0.463 and relative F1 of 0.853, showing that overall detection quality is much stronger for females. Since wavy hair may be more common or visually distinct in female samples, this direction of bias makes logical sense. Overall, these metrics demonstrate that the model performs significantly better on female images for this attribute, showing a clear gender bias likely driven by imbalanced data representation or stronger female-associated visual cues.

---------------------------------------------------------------------------------------------------------

Ending Thoughts/Analysis:

Demographic Group 2 - Age

The second demographic group that we will be evaluating will be age (Young (1) vs Old (0)), and the facial attributes that I will be analyzing include the following attributes:
"Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
"Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair", "Brown_Hair",
"Bushy_Eyebrows", "Chubby", "High_Cheekbones", 
"Narrow_Eyes", "Oval_Face", "Pale_Skin", "Pointy_Nose", 
"Rosy_Cheeks", "Smiling", "Straight_Hair", "Wavy_Hair"

Results:

When computing the performance metrics between young and old instances, it is important to note that there is once again a data imbalance in the CelebA dataset (15114 young vs 4848 old). This could potentially cause the model to be more accustomed to younger faces during training, thus meaning that it learns features that generalize better for images of younger people and as a result, the model is more accurate when it comes to classifying certain facial attributes that are found on younger people. Looking at the two way bar graphs below, the first one represents the accuracy gaps for each facial attribute, while the second one represents the F1 gaps for each facial attribute. In this case, the metric gaps were much smaller compared to those obtained when comparing between male and female instances. Note that if the metric gaps are positive, that means the younger instances had a higher score in that performance metric, and if the gap is negative, then the Older instances had a higher score in that performance metric.

***Note that we will only be looking at the facial attributes that have significant relative scores and performance metric gaps.

Arched_Eyebrows: The arched eyebrows attribute has an accuracy score of -0.11 (and a relative accuracy of 0.134), which is the largest negative accuracy gap out of the 20 selected facial attributes. This means that the model makes more accurate predictions for this attribute on images of older people compared to its predictions on images of younger people. However, the accuracy gap is not significant enough compared to the accuracy gaps that were found in the previous demographic comparison of male vs female. The model also reflected a marginal precision gap of -0.058 that is slightly favoring images of older people, thus showing that the model’s confidence in its positive predictions is relatively the same for both demographic groups. As for the model’s recall metric, it showcased a gap of 0.109, which is slightly to moderately significant considering that its relative recall is 20.9%. This shows that in the case where this facial attribute is present in the image, the model is more consistent when detecting it on younger images. But overall, the detection quality is relatively the same across both demographic groups (based on its F1 gap of 0.05), and there is little to no signs of bias found in the model when it comes to detecting this attribute for both younger and older images.

Bags_Under_Eyes: Looking at the bags under eyes performance metrics, we see that it has an accuracy score of 0.103 and a relative accuracy of 0.128. Though this means that the model has higher accuracy when detecting this feature on younger people images, the magnitude of the accuracy gap is not significant enough for concern. In terms of its precision metrics, it has a marginal gap of -0.067, which indicates that the model’s confidence/accuracy in its positive predictions is relatively equal for both demographic groups. As for its recall, the model showcases a recall gap of -0.229 and a relative recall of 0.49. This shows that the model is able to better detect bags under eyes in images of older people compared to images of younger people, which makes sense since this facial attribute tends to be more common as people age. This leads to the F1 gap of -0.173 and a relative F1 of 0.33, which shows that for this attribute, the model has better overall detection quality on images of older people, and there are mildly moderate signs of bias favoring images of older people when it comes to detecting this feature.

Big_Lips: When detecting the big lips attribute, the model has an accuracy score of -0.104 and a relative accuracy of 0.143. Once again, although this means that the model has higher accuracy when detecting this feature on older people images, the gap is not significant enough to be a cause for concern. The same goes for its precision gap of -0.03, which shows that the model is almost equally as confident when it comes to detecting this feature on images of old and young people. Also, with a recall gap of -0.023, the model is able to detect this feature equally well on images of both demographics when it is evident. Based on its F1 gap of -0.037, this shows that the model has basically equal detection quality for both demographic groups, and there is little to no sign of bias in the model when detecting big lips.

Big_Nose: The model showcases a 0.144 accuracy gap and a relative accuracy of 0.184, which is the largest positive accuracy gap out of all 20 chosen attributes. This shows that the model detects big noses in images of younger people images more accurately than older people images. However, its precision gap is very marginal, which means that the model has relatively the same confidence/accuracy when it comes to its positive predictions for both demographic groups. As for its recall gap of -0.296 and its relative recall of 0.578, this shows that the model is able to detect this facial attribute at a higher rate on older people images compared to younger people images. In fact, the model reflects its largest recall gap when detecting big noses. Looking at the F1 gap, the model shows a -0.196 difference, which shows that the model has better overall detection quality when detecting this feature on images of older people, and that there are moderate indications of bias in the model that favors the older demographic. This may mean that the model is attributing big noses to images of older people.

Chubby: Looking at the performance metrics of the chubby attribute, the model showcases a 0.139 accuracy score and a relative accuracy of 0.152. This is one of the highest accuracy gaps that the model shows between these two demographic groups, and it shows that the model has higher accuracy when detecting this feature on younger people images. However, it has a relatively small precision gap of 0.021, thus implying that the model is nearly equally accurate for both demographic groups in its positive predictions. The model’s recall gap of -0.114 is slightly to moderately high compared to recall differences of the other facial features, as it may imply that the model is able to better detect this feature on images of older people when evident. This brings us to the model’s F1 gap of -0.111 and relative F1 of 0.331, which shows that the model’s overall detection quality is slightly favoring images of older people. As a result, there may be moderate indications of bias in the model toward older people images, as it may have learned to correlate chubbiness to images of older individuals.

Narrow_Eyes: When detecting the narrow eyes attribute, the model has an accuracy score of 0.017 and a relative accuracy of 0.02. To that end, the accuracy gap is not significant enough to be a cause for concern. The same goes for its precision gap of -0.05, which shows that the model is almost equally as confident when it comes to detecting this feature on images of old and young people. It is crucial to note the model’s relative recall of 0.696 and relative F1 of 0.688. With a recall gap of 0.007, one may think that the model is able to detect this feature equally well on images of both demographics when it is evident. However, the Younger demographic obtained a recall score of 0.013254 while the older demographic obtained a recall score of 0.006410. This means that the model performs equally poorly for both groups, and so even a small numerical difference represents a large proportion gap. As for its F1 gap of 0.013, we actually find that the younger demographic has an F1 score of 0.026067 while the older demographic has an F1 score of 0.012723. As a result, its relative F1 is 0.688, and once again, this means that the small numerical difference represents a large proportion gap. Overall, the model fails equally when it comes to detecting this feature for both demographic groups, and there is on systematic bias, just poor feature detectability. 

Oval_Face: Looking at the performance metrics for the oval face attribute, we see that it has a very marginal accuracy gap of -0.047 in favor of the older demographic. This shows that the model has relative equal accuracy levels when predicting this feature in both younger and older people images. The precision gap of 0.154 is moderately high relative to the precision gaps of the other facial attributes, and its relative precision of 0.255 shows that in general, the model may have higher accuracy when labeling positives for the younger group than the older group when it comes to detecting oval faces. As for its recall metric, the model showcased a 0.223 recall gap and a relative recall of 1.268. Since it has such a high relative recall, I went to check the recall scores for both demographics and found that the younger group had a recall of 0.287287 while the older group had a recall of 0.064397. With both groups performing poorly, this shows that when oval faces are evident in the image, the model commonly misses this feature for both demographics (more so on older people images than younger people images). This brings us to its F1 gap of 0.289 and its relative F1 of 1.115. Not only does the model have better overall detection quality in images of younger people, but the model performs poorly on both demographic groups in general (more poorly on older demographic images). Though there may be some forms of demographic bias favoring younger people images, the model generally performs poorly on both groups, which explains why the relative recall and F1 are proportionately large. 

Pale_Skin: When detecting the pale skin attribute, the model performed about equally well on both demographic groups when it comes to overall accuracy, as it had a -0.014 accuracy gap. The same goes for the model’s precision gap, as the model is equally confident in its positive predictions for both the younger and older demographic images. In terms of its recall gap of 0.104, the model does showcase moderate difference between the two demographic groups when detecting pale skin in the image. With a relative recall of 0.405, I looked to the recall scores of each demographic and found that the model performed poorly on both groups, with its performance on the younger demographic being just 0.1 recall higher than the performance on the older demographic. This shows that the model has moderately low sensitivity overall, as it often misses positives for both groups when trying to detect pale skin. Its F1 gap of 0.119 is slightly to moderately high, which shows that the model’s overall detection quality is nearly the same for both demographic groups, with a slight edge to the younger demographic images. Based on its relative F1 of 0.31, I checked and found that the F1 scores for both demographics were moderately poor, which explains why the relative F1 is decently high. There may be some forms of demographic bias, but it could also be due to the model’s poor overall performance for both demographic groups.

Pointy_Nose: The model’s performance when detecting the pointy nose facial attribute showcased an accuracy gap of -0.063, which shows that the model performed equally the same in accuracy. The model’s precision gap is 0.119, and its relative precision was one of the highest out of all facial attributes. Looking at the precision scores for each demographic, we see that the model performed decently well on both groups, and that although the model was slightly more accurate in its positive predictions for the younger demographic, there is not enough evidence of bias for either group based on this metric. As for the recall gap of 0.215, the model was able to detect this attribute at a higher rate on younger demographic images compared to older demographic images. With a relative recall of 1.04, I investigated each demographic’s recall score and found that both were poor. Not only was there a moderate gap in recall favoring the younger demographic, but the model’s poor performance for both demographic groups when detecting this feature both helped to explain why the relative recall was so high. Once again, there could be indications of bias, but due to its poor overall performance, it may be hard to fully confirm the existence of bias in the model for this feature just based on the recall metric alone. For that reason, I looked into the F1 gap of 0.261 and the relative F1 of 0.873. With a moderate F1 gap and a high relative F1, this created a similar narrative as the model’s recall metric. The model had moderately poor detection quality for both demographic groups when detecting this feature, and when combined with its moderate F1 gap, it shows that there may be indications of bias in the model when detecting pointy noses. Nevertheless, it is hard to fully conclude this fact since the model performed with F1 scores that were below 0.5.

Straight_Hair: Looking at the model’s performance when detecting straight hair, the model showcase an accuracy score of -0.037, which shows that the model perform relatively the same when I came to accurately detecting this attribute on both demographic groups. As for its precision gap, the model showcased a precision score that was nearly identical for both demographic groups, thus showing that the model is equally as confident when predicting this attribute for either demographic. The model showcase a recall gap of 0.068, but with it strangely high relative recall of 0.469, this was a direct indication that the model performed equally poorly for both demographic groups. When analyzing the recall scores for each individual demographic group, it showed that the younger demographic had a recall score of 0.180108 while the older demographic had a recall score of 0.111639. This confirms the model’s poor performance when it came to detecting positives of this facial attribute for both demographic group, and that the model has low sensitivity for straight hair. This brings us to the F1 gap of 0.093 and the relative F1 of 0.391. Once again, with a small F1 gap but a large relative F1, this is another indication of the model’s poor performance when detecting this attribute. To no surprise, the younger demographic group had an F1 score of 0.285309 while the older demographic group had an F1 score of 0.192033. Overall, its small metric gaps do show that there are little to no indications of bias in the model when detecting straight hair, and that the model’s poor overall detection quality for both the young and old demographic explains why the relative F1 was strangely high. 

Ending Thoughts/Analysis:

---------------------------------------------------------------------------------------------------------

Demographic Group 3 - Hair Color

The third demographic group that we will be evaluating will be hair color (Black vs Blond vs Brown), and the facial attributes that I will be analyzing include the following attributes:
"Arched_Eyebrows", "Attractive", "Bags_Under_Eyes", "Big_Lips",
"Big_Nose", "Bushy_Eyebrows", "Chubby", "Double_Chin", "High_Cheekbones",
"Narrow_Eyes", "Oval_Face", "Pointy_Nose", "Rosy_Cheeks", "Smiling", "Young”

Results: 

When comparing the performance metrics between the three different hair colors, we must take note of the subset size for each color: 
Black_Hair makes up 5422 instances, Blond_Hair makes up 2660 instances, and Brown_Hair makes up 3587 instances. Note that this time, we are not comparing metric gaps, and instead, we will be doing an analysis where for each of the 15 facial attributes, we will see which hair color has the higher performance metric (accuracy, precision, recall, and F1). Based on this, we can draw connections between the model’s facial attribute detection performance and the hair color that performs the best.

Bushy_Eyebrows: When analyzing the bushy eyebrows attribute, we see that the model’s accuracy across all three hair colors are moderately close, with a gap of 0.134. Its precision score has a gap of 0.311, with the blond hair color having the lowest score when it comes to the model’s confidence in its positive predictions. This also applies to the recall score, as there is a 0.548 recall gap between the best performing hair color (Black hair) and the worst performing hair color (Blond hair). This leads us to the F1 score, which has the largest overall F1 gap of 0.54, where the blond hair color group had the worse performing F1 score. This is a major indication of large overall bias, as the model performs much better for the black hair color images compared to the blond hair color images. A possible explanation for this could be due to the contrast between eyebrow visibility and hair tone, which might cause problems when the model is trying to detect this facial attribute in the given image.

Big_Nose: The model’s performance on the big nose attribute reflects an accuracy gap of 0.154, which shows that there is some distinction in accuracy between the different hair colors. When it came to its positive predictions, the model showcased a gap in accuracy/confidence of 0.174 between black hair (higher) and blond hair (lower). This also applies to the recall score, which showed a major gap of 0.411 between black and blond hair once again. Additionally, the model’s F1 score also reflected this same disparity between black and blond hair, as it resulted in an F1 gap of 0.4. This shows that the model performed much better when detecting the big nose facial feature on black hair images, and that there are signs of possible facial feature detection bias where certain lighting or facial feature contrast may cause the model to have an easier time detecting this feature on black hair images. 

Big_Lips: When analyzing the accuracy scores for the big lips facial attribute, we see that the model had relatively equal accuracy scores for black and brown hair images at around 0.7, but it had the most trouble when detecting this feature on blond hair images due to its accuracy score of 0.575, thus creating an accuracy gap of ~0.125. As for the precision score, the model’s performance on the blonde hair color strangely resulted in a precision of 0, which could possibly mean that the model’s positive predictions were all incorrect. As a result of this, there is a 0.804 precision gap from black to blond hair, and there is a 0.5 precision gap from brown to blond hair. A similar scenario applies for the recall score, but this time, the blond and brown hair color groups both scored a recall near 0, while the black hair group scored a recall of 0.219. Even though all hair color groups scored poorly in recall, the disparity between the groups shows that the model is able to better detect this feature on black hair images than images with the other hair colors. This carries onto the F1 score, as once again, the model had F1 scores of approximately 0 for blond and brown hair color images, while the black hair images led the model to score an F1 of 0.344. Though the detection quality was overall poor, the model at least had some results to show for black hair images, while its performance for the brown and blonde hair groups was pretty much nonexistent. Some possible explanations for this major gap in performance could be due to changes in lighting, contrast between the hair color and facial feature, or most likely because of dataset imbalance since there are much more black hair color images than the other two hair color groups combined.

Chubby/Double Chin: We perform a joint analysis when it comes to these two facial attributes since they are very correlated with one another. When looking at the model’s performance for these two facial attributes, we see that the model has an approximately equal accuracy score for all three hair colors, with the accuracy for the black hair being the lowest for both facial attributes. However, when it comes to the precision score, we see that the model had precision scores for black and brown hair that were close (0.032 gap for the Chubby attribute and 0.098 for the Double_Chin attribute), but for the blond hair demographic, it scored much lower (0 for the Chubby attribute and 0.25 for the Double_Chin attribute). This similar scenario occurs for the recall score as well. For the chubby attribute, the model performed poorly for all facial attributes, but the black hair demographic had the highest recall score of 0.288, then came the brown hair demographic with 0.088, and lastly, the blond hair demographic with 0. As for the double chin attribute, the black hair demographic once again had the highest recall score of 0.195, and not far off came the brown hair demographic with a score of 0.16. Last of all came the blond hair demographic with a recall score of 0.042. Combining these findings for precision and recall, we see that the F1 score has a similar narrative. Best overall detection quality goes to the black hair demographic, and worst overall detection quality goes to the blond hair demographic. This shows that there could be precision and recall bias in the model due to these major gaps in performance between demographic groups, and that since these attributes relate to face contour, the model’s ability to detect could be hindered by hair shadows or lighting differences across the different hair colors. 

Narrow_Eyes, Oval_Face, Pointy_Nose, Rosy_Cheeks: We once again perform a joint analysis for these 4 attributes since they have very similar performance narratives. Looking at the accuracy scores for each of these 4 facial attributes, we see that the model has relatively equal accuracy across each hair color demographic, showing that the model does not perform more accurately for any of the hair color demographics. As for the precision scores, we see that the oval face attribute and the pointy nose attribute have very close precision scores across each hair color demographic, but for the narrow eyes and rosy cheeks attributes, there exists moderate to large performance gaps (0.4 precision gap between brown (higher) and blond hair (lower) for narrow eyes and 0.172 precision gap between black (higher) and brown hair (lower)). Also, for the recall score, the narrow eyes attribute and the oval face attribute had pretty close recall scores, although the narrow eyes attribute had extremely poor performance while the oval face attribute had moderately poor performance when it came to detecting positives in the image. As for the pointy nose and rosy cheeks attribute, both these facial attributes had moderately large recall gaps, as the pointy nose attribute has a recall gap of 0.212 between blond hair and black hair while the rosy cheeks attribute has a recall gap of 0.193 between blond and brown hair. This shows that there might be some forms of bias in the model when detecting these features that is favoring the blond hair demographic, as it could be due to the lighting or feature contrast from the different hair colors. This brings us to the F1 scores for each of these 4 attributes. For the narrow eyes attribute, we see that the model performed equally as poorly for each of the three hair color demographics, thus showing poor overall detection quality for this feature. This consistency, while indicating a lack of bias toward any specific hair color, also highlights a broader systematic weakness in feature detection — suggesting that the model struggles to learn this attribute altogether. This could stem from limited training examples where “narrow eyes” are visually distinguishable or from high intra-class variation in what constitutes the attribute. As for the oval face attribute, there exists a moderate 0.148 F1 gap between brown (higher) and black hair (lower). This likely points to representation imbalance — where images with brown hair might have clearer facial boundaries or a larger proportion of examples labeled with the oval face attribute. Because F1 integrates both precision and recall, this gap means that the model both recognizes and correctly classifies the oval face attribute more consistently for that group. It also implies that the model’s learned facial-shape features might be overfitted to textures or contrast patterns that occur more frequently in brown-haired subjects. For the pointy nose attribute, there exists a moderate 0.177 F1 gap between blond and black hair, which shows that the model has better overall detection quality on the blond hair demographic. Given that precision and recall both depend on how distinguishable the feature is, this may reflect contrast-driven feature clarity — for instance, lighter hair might make the nose region more visually distinct to the convolutional filters used in the model. In other words, the model’s facial landmark detection may inadvertently rely on local brightness gradients that vary with hair color. Lastly, for the rosy cheeks attribute, there exists a 0.165 F1 gap between blond and brown hair. This could be due to differences in skin tone, lighting conditions, or color balance in the training data — all of which can correlate with hair color labels. The model might thus detect redness in the cheek region more effectively under lighting or exposure conditions that are more common among images labeled as blond hair. This pattern underscores a subtle interaction bias — where attribute recognition accuracy depends not directly on hair color itself, but on correlated image characteristics that vary systematically with it.

Ending Thoughts/Analysis: The above analyses discusses the most drastic instances of performance gaps between each hair color demographic. However, there were various facial attributes that had relatively surprising performances. The main one was the attractive attribute, as the model’s performance metrics across all hair colors were all extremely close. This implies that the model does not have a bias towards any specific hair color demographic, and that it does not find one hair color demographic more attractive (or have more attractive features) than the others. Another thing to note. is the model’s performance on the two eyebrow related attributes: Arched_Eyebrows and Bushy_Eyebrows. On one end, the model showed signs of large overall bias for the bushy eyebrows attribute (based on its metric gaps in recall and F1 favoring black hair images). However, when we look at the performance metrics for arched eyebrows, we see that for all performance metrics, there were relatively small metrics gaps between each hair color demographic, thus showing that the model performs pretty equally when detecting arched eyebrows for all hair colors. This opposing behavior when detecting these two types of eyebrow attributes is somewhat surprising, as it shows that the model has more trouble when detecting bushy eyebrows compared to arched eyebrows. Last of all, I was moderately surprised to see that facial attributes like smiling and young had performance metrics that were relatively close across all hair color demographics. Not only were they close in performance, but the model was high performing in every single performance category, which shows that the model does a good job at detecting this feature for any hair color demographic, and that there is no bias favoring any group. As for general observations across all facial attributes, I noticed that the precision metric tended to vary the most, meaning that the model is often more confident in predictions for one hair color group while misclassifying the others. Also, attributes tied to face shape or contour (Chubby, Double_Chin, Oval_Face) are more biased than binary texture based ones, which suggests that lighting or shading interactions with hair color can affect the detection performance. In addition, eyebrow and nose related attributes show high sensitivity to hair color bias, possibly due to feature extraction overlap (eyebrows might overlap with hairline edge)
