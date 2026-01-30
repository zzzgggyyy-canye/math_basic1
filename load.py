import pandas as pd

# 读取CSV文件
file_path = 'C:/Users/37871/Desktop/2026_MCM-ICM_Problems/2026_MCM_Problem_C_Data.csv'
df = pd.read_csv(file_path)

# 显示数据的基本信息
print(f"数据形状: {df.shape}")
print(f"\n列名: {list(df.columns)}")
print(f"\n前5行数据:")
print(df.head())

# 显示数据的基本统计信息
print(f"\n数据类型:")
print(df.dtypes)

# 查看数据基本信息
print(f"\n数据基本信息:")
print(df.info())

# 如果需要查看所有列，可以设置显示选项
pd.set_option('display.max_columns', None)  # 显示所有列
print(f"\n前3行完整数据:")
print(df.head(3))