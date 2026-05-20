import pandas as pd

df = pd.read_csv("data/adhdata.csv")

print("Boyut:", df.shape)
print("\nİlk 5 satır:")
print(df.head())
print("\nSütun isimleri:")
print(df.columns.tolist())
print("\nVeri tipleri:")
print(df.dtypes)
print("\nEksik değer var mı:")
print(df.isnull().sum().sum())
print("\nHedef sütun varsa değer dağılımı:")
# Genellikle 'label' veya 'class' adında olur
for col in df.columns:
    if df[col].nunique() < 5:
        print(f"\n{col}:\n{df[col].value_counts()}")


import pandas as pd

df = pd.read_csv("data/adhdata.csv")

# Özne bazında özet
subject_info = df.groupby(['ID', 'Class']).size().reset_index(name='satir_sayisi')
print("Özne bazında satır sayıları:")
print(subject_info.to_string())
print(f"\nToplam özne sayısı: {df['ID'].nunique()}")
print(f"ADHD özne sayısı: {df[df['Class']=='ADHD']['ID'].nunique()}")
print(f"Control özne sayısı: {df[df['Class']=='Control']['ID'].nunique()}")

print(df["ID"].nunique())
print(df["ID"].value_counts().head())
print(df.groupby("ID")["Class"].first().value_counts())