import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os


file_path = 'C:\\Users\\HP\\Downloads\\archive\\twitter_training.csv'
df = pd.read_csv(file_path)


df.columns = ['ID', 'Topic', 'Sentiment', 'Text']


df.dropna(subset=['Text'], inplace=True)


plt.figure(figsize=(8, 4))
sns.countplot(data=df, x='Sentiment', order=df['Sentiment'].value_counts().index)
plt.title('Sentiment Distribution')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.tight_layout()
plt.show()


font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf' 
if not os.path.exists(font_path):
    font_path = 'C:/Windows/Fonts/arial.ttf'  


for sentiment in df['Sentiment'].value_counts().index:
    text = " ".join(df[df['Sentiment'] == sentiment]['Text'])
    wordcloud = WordCloud(width=800, height=400, background_color='white', font_path=font_path).generate(text)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(f'Word Cloud for {sentiment} Sentiment')
    plt.tight_layout()
    plt.show()
