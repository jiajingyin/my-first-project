
import pandas as pd

data = {
    '用户ID': [101, 102, 103, 104, 105],
    '用户名': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],
    '商品类别': ['电子产品', '服饰', '电子产品', '家居', '服饰'],
    '商品单价': [1200, 300, 800, 150, 200],
    '购买数量': [1, 3, 2, 5, 4]
}
df = pd.DataFrame(data)

df['消费金额']=df['商品单价'] * df['购买数量']

max_spend_user= df[df['消费金额'] == df['消费金额'].max()]

avg_spend = df['消费金额'].mean()

electronic_total = df[df['商品类别'] == '电子产品']['购买数量'].sum(axis=0)

print("用户消费分析：\n", df)
print("\n消费金额最高的用户：\n", max_spend_user)
print("\n平均消费金额：", avg_spend)
print("电子产品总购买数量：", electronic_total)