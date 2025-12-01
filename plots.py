import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Example data
categories = ["Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
                        "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair", "Brown_Hair",
                        "Bushy_Eyebrows", "Chubby", "High_Cheekbones", 
                        "Narrow_Eyes", "Oval_Face", "Pale_Skin", "Pointy_Nose", 
                        "Rosy_Cheeks", "Smiling", "Straight_Hair", "Wavy_Hair"]

values = [0.05, 0.209, -0.173, -0.003, -0.037, -0.196, 0.08, 0.041, 0.035, -0.013, -0.111,
          0.033, 0.013, 0.289, 0.119, 0.261, 0.048, 0.018, 0.093, 0.024]

# Create figure (wider for long labels)
fig, ax = plt.subplots(figsize=(14, 4))

# Plot bars
ax.bar(categories, values, color=['steelblue' if v >= 0 else 'salmon' for v in values])

# Add a horizontal line at y=0
ax.axhline(0, color='black', linewidth=0.8)

# Labels and title
ax.set_ylabel('F1 Gap')
ax.set_title('F1 Gaps of All 20 Attributes Based on Age')

# Rotate x labels to prevent overlap
plt.xticks(rotation=45, ha='right')

male_patch = mpatches.Patch(color='steelblue', label='Young')
female_patch = mpatches.Patch(color='salmon', label='Old')

# Add more padding at the bottom
plt.tight_layout()
ax.legend(handles=[male_patch, female_patch], loc='upper right')


plt.show()


