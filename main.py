import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
import warnings
import os
import tkinter as tk
from tkinter import filedialog
import re

warnings.filterwarnings('ignore')


# 1. 加载外部CSV文件
def load_external_data(file_path=None):
    """
    加载外部CSV文件，支持多种方式
    """
    if file_path is None:
        # 尝试默认文件名
        default_files = [
            "2026_MCM_Problem_C_Data.csv",
            "data.csv",
            "MCM_Problem_C_Data.csv",
            "dancing_with_stars_data.csv"
        ]

        for default_file in default_files:
            if os.path.exists(default_file):
                print(f"找到默认文件: {default_file}")
                file_path = default_file
                break

        # 如果未找到默认文件，让用户选择文件
        if file_path is None:
            print("未找到默认数据文件，请手动选择CSV文件...")
            root = tk.Tk()
            root.withdraw()
            file_path = filedialog.askopenfilename(
                title="选择数据文件",
                filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
            )
            root.destroy()

    if not file_path:
        print("错误: 未指定数据文件路径")
        return None

    if not os.path.exists(file_path):
        print(f"错误: 文件不存在 - {file_path}")
        return None

    try:
        # 尝试读取CSV文件
        print(f"正在读取文件: {file_path}")

        # 尝试多种编码
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        df = None

        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                print(f"使用{encoding}编码成功读取文件")
                break
            except UnicodeDecodeError:
                continue

        if df is None:
            print("无法用任何编码读取文件")
            return None

        print(f"成功读取数据: {df.shape[0]}行, {df.shape[1]}列")
        print(f"前5行数据预览:")
        print(df.head())

        return df

    except Exception as e:
        print(f"读取文件时出错: {e}")
        return None


# 2. 数据预处理函数 - 根据实际列名修改
def preprocess_data(df):
    """
    对加载的数据进行预处理，根据实际列名调整
    """
    df_processed = df.copy()

    print("\n=== 原始数据列名 ===")
    print(list(df_processed.columns))

    # 重命名列名以匹配我们的模型
    column_mapping = {
        'celebrity_name': 'celebrity',
        'ballroom_partner': 'pro_partner',
        'celebrity_industry': 'industry',
        'celebrity_age_during_season': 'age',
        'season': 'season',
        'results': 'results',
        'placement': 'placement'
    }

    # 应用重命名
    df_processed.rename(columns=column_mapping, inplace=True)

    # 提取周数信息
    print("\n=== 提取周数信息 ===")

    # 找出所有评委评分列
    judge_score_columns = [col for col in df_processed.columns if 'judge' in col.lower() and 'score' in col.lower()]
    print(f"找到{len(judge_score_columns)}个评委评分列")

    # 提取周数信息
    week_pattern = r'week(\d+)_judge\d+_score'
    weeks = set()
    for col in judge_score_columns:
        match = re.search(week_pattern, col)
        if match:
            weeks.add(int(match.group(1)))

    weeks = sorted(list(weeks))
    print(f"数据中包含的周数: {weeks}")

    # 将宽格式数据转换为长格式
    print("\n=== 转换数据为长格式 ===")

    # 创建空列表存储转换后的数据
    long_format_data = []

    for week in weeks:
        # 找出本周的所有评委评分列
        week_judge_cols = [col for col in judge_score_columns if f'week{week}_' in col]

        if len(week_judge_cols) == 0:
            continue

        # 计算本周的总评委分
        # 首先检查这些列是否存在
        existing_cols = [col for col in week_judge_cols if col in df_processed.columns]

        if len(existing_cols) > 0:
            # 计算本周总评委分（忽略NaN值）
            week_judge_scores = df_processed[existing_cols].sum(axis=1, skipna=True)

            # 创建一个临时的DataFrame
            temp_df = df_processed[['celebrity', 'pro_partner', 'industry', 'age',
                                    'season', 'results', 'placement']].copy()
            temp_df['week'] = week
            temp_df['judge_score'] = week_judge_scores

            # 根据results列判断本周是否被淘汰
            # 假设results列格式为："Safe;Safe;Eliminated;..."
            if 'results' in temp_df.columns:
                # 将results分割为列表
                results_list = temp_df['results'].fillna('').str.split(';')

                # 判断本周的结果
                def get_week_result(results, week):
                    if isinstance(results, list) and len(results) >= week:
                        return results[week - 1] if week - 1 < len(results) else 'Unknown'
                    return 'Unknown'

                temp_df['week_result'] = results_list.apply(lambda x: get_week_result(x, week))
                temp_df['eliminated'] = temp_df['week_result'].apply(lambda x: 1 if 'Eliminated' in str(x) else 0)
            else:
                # 如果没有results列，使用placement和week来推断
                # 假设如果placement <= week，则在该周被淘汰
                temp_df['eliminated'] = 0

                # 如果placement是数值类型
                if pd.api.types.is_numeric_dtype(temp_df['placement']):
                    temp_df.loc[temp_df['placement'] <= week, 'eliminated'] = 1

            long_format_data.append(temp_df)

    # 合并所有周的数据
    if long_format_data:
        df_long = pd.concat(long_format_data, ignore_index=True)
        print(f"转换后的长格式数据形状: {df_long.shape}")
    else:
        print("无法转换数据格式")
        return None

    # 处理缺失值
    print("\n=== 处理缺失值 ===")

    # 检查是否有缺失的评委分数
    missing_scores = df_long['judge_score'].isnull().sum()
    if missing_scores > 0:
        print(f"  缺失评委分数: {missing_scores}个")
        # 用该选手其他周的平均分填充
        celeb_means = df_long.groupby('celebrity')['judge_score'].transform('mean')
        df_long['judge_score'].fillna(celeb_means, inplace=True)

    # 处理行业列
    if 'industry' in df_long.columns:
        df_long['industry'].fillna('Unknown', inplace=True)

    # 处理年龄列
    if 'age' in df_long.columns:
        # 转换为数值类型
        df_long['age'] = pd.to_numeric(df_long['age'], errors='coerce')
        # 用中位数填充缺失值
        median_age = df_long['age'].median()
        df_long['age'].fillna(median_age, inplace=True)
        print(f"  年龄列缺失值用中位数{median_age}填充")

    # 添加性别列（如果不存在）
    if 'gender' not in df_long.columns:
        # 这里我们可以根据名字或其他信息推断，暂时设为随机
        np.random.seed(42)
        df_long['gender'] = np.random.choice(['Male', 'Female'], len(df_long))
        print("  添加性别列（随机值）")

    # 确保数据格式正确
    df_long['season'] = pd.to_numeric(df_long['season'], errors='coerce')
    df_long['week'] = pd.to_numeric(df_long['week'], errors='coerce')
    df_long['judge_score'] = pd.to_numeric(df_long['judge_score'], errors='coerce')
    df_long['eliminated'] = pd.to_numeric(df_long['eliminated'], errors='coerce')

    # 移除无效行
    original_len = len(df_long)
    df_long = df_long.dropna(subset=['season', 'week', 'judge_score', 'eliminated'])
    removed = original_len - len(df_long)
    if removed > 0:
        print(f"  移除无效行: {removed}行")

    print(f"\n数据预处理完成，处理后形状: {df_long.shape}")
    print("\n处理后的列名:", list(df_long.columns))

    return df_long


# 3. 逆向优化模型
def reconstruct_votes_percentage(judge_scores, eliminated):
    """
    根据评委分数和淘汰结果，估计观众投票份额（百分比法）
    """
    n = len(judge_scores)

    if n <= 1:
        return np.ones(n) / n

    judge_percentage = judge_scores / judge_scores.sum()

    def objective(vote_shares):
        zipf_values = 1 / np.arange(1, n + 1)
        zipf_values = zipf_values / zipf_values.sum()
        return np.sum((vote_shares - zipf_values) ** 2)

    def constraint_func(vote_shares):
        total_scores = 0.5 * judge_percentage + 0.5 * vote_shares
        constraints = []
        eliminated_indices = np.where(eliminated == 1)[0]
        safe_indices = np.where(eliminated == 0)[0]

        for i in eliminated_indices:
            for j in safe_indices:
                constraints.append(total_scores[j] - total_scores[i])

        return np.array(constraints)

    x0 = np.ones(n) / n
    bounds = [(0, 1) for _ in range(n)]
    cons = {'type': 'ineq', 'fun': constraint_func}

    try:
        result = minimize(objective, x0, bounds=bounds, constraints=cons, method='SLSQP')

        if result.success:
            return result.x
        else:
            print(f"优化失败: {result.message}")
            return x0
    except Exception as e:
        print(f"优化过程中出错: {e}")
        return x0


# 4. MCMC采样函数
def mcmc_sampling(judge_scores, eliminated, iterations=1000):
    n = len(judge_scores)

    if n <= 1:
        return np.ones((iterations, n)) / n

    samples = []
    current = np.random.dirichlet(np.ones(n))
    judge_percentage = judge_scores / judge_scores.sum()

    accepted = 0
    for i in range(iterations):
        perturbation = np.random.normal(0, 0.01, n)
        proposal = current + perturbation
        proposal = np.abs(proposal)
        proposal = proposal / proposal.sum()

        total_scores = 0.5 * judge_percentage + 0.5 * proposal
        eliminated_indices = np.where(eliminated == 1)[0]
        safe_indices = np.where(eliminated == 0)[0]

        if len(eliminated_indices) > 0 and len(safe_indices) > 0:
            if np.all(total_scores[eliminated_indices].max() <= total_scores[safe_indices].min()):
                current = proposal
                accepted += 1

        samples.append(current.copy())

    acceptance_rate = accepted / iterations if iterations > 0 else 0
    print(f"MCMC接受率: {acceptance_rate:.2%}")

    return np.array(samples)


# 5. 可视化函数
def visualize_results(week_data, season, week):
    """
    可视化分析结果
    """
    fig = plt.figure(figsize=(18, 12))

    # 1. 估计的投票份额
    ax1 = plt.subplot(2, 3, 1)
    colors = ['red' if e == 1 else 'green' for e in week_data['eliminated']]
    bars = ax1.bar(range(len(week_data)), week_data['estimated_vote_share'], color=colors)
    ax1.set_xticks(range(len(week_data)))
    ax1.set_xticklabels(week_data['celebrity'], rotation=45, ha='right')
    ax1.set_title(f'估计投票份额\n赛季{season}第{week}周', fontsize=14)
    ax1.set_ylabel('投票份额')
    ax1.grid(True, alpha=0.3)

    # 添加数值标签
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.2%}', ha='center', va='bottom', fontsize=9)

    # 2. 评委分与投票份额关系
    ax2 = plt.subplot(2, 3, 2)
    scatter = ax2.scatter(week_data['judge_score'], week_data['estimated_vote_share'],
                          c=week_data['eliminated'], cmap='RdYlGn', s=100)

    # 为每个点添加标签
    for i, row in week_data.iterrows():
        ax2.text(row['judge_score'], row['estimated_vote_share'],
                 f"{i + 1}", fontsize=9, ha='center', va='center')

    ax2.set_xlabel('评委分数')
    ax2.set_ylabel('估计投票份额')
    ax2.set_title('评委分 vs 投票份额', fontsize=14)
    ax2.grid(True, alpha=0.3)

    # 3. 综合得分排名
    ax3 = plt.subplot(2, 3, 3)
    week_data_sorted = week_data.sort_values('combined_score', ascending=False)
    bars3 = ax3.bar(range(len(week_data_sorted)), week_data_sorted['combined_score'])
    ax3.set_xticks(range(len(week_data_sorted)))
    ax3.set_xticklabels(week_data_sorted['celebrity'], rotation=45, ha='right')
    ax3.set_title('综合得分排名（评委50% + 投票50%）', fontsize=14)
    ax3.set_ylabel('综合得分')
    ax3.grid(True, alpha=0.3)

    # 4. 置信区间可视化
    ax4 = plt.subplot(2, 3, 4)
    for i in range(len(week_data)):
        ax4.errorbar(i, week_data['mcmc_vote_share_mean'].iloc[i],
                     yerr=[[week_data['mcmc_vote_share_mean'].iloc[i] - week_data['vote_share_ci_lower'].iloc[i]],
                           [week_data['vote_share_ci_upper'].iloc[i] - week_data['mcmc_vote_share_mean'].iloc[i]]],
                     fmt='o', capsize=5,
                     color='red' if week_data['eliminated'].iloc[i] == 1 else 'green',
                     markersize=8)
    ax4.set_xticks(range(len(week_data)))
    ax4.set_xticklabels(week_data['celebrity'], rotation=45, ha='right')
    ax4.set_title('投票份额的95%置信区间', fontsize=14)
    ax4.set_ylabel('投票份额（MCMC均值）')
    ax4.grid(True, alpha=0.3)

    # 5. 评委分数分布
    ax5 = plt.subplot(2, 3, 5)
    ax5.hist(week_data['judge_score'], bins=10, alpha=0.7, color='skyblue', edgecolor='black')
    ax5.set_xlabel('评委分数')
    ax5.set_ylabel('频率')
    ax5.set_title('评委分数分布', fontsize=14)
    ax5.grid(True, alpha=0.3)

    # 6. 行业分布（如果有）
    ax6 = plt.subplot(2, 3, 6)
    if 'industry' in week_data.columns and week_data['industry'].nunique() > 1:
        industry_counts = week_data['industry'].value_counts()
        wedges, texts, autotexts = ax6.pie(industry_counts.values,
                                           labels=industry_counts.index,
                                           autopct='%1.1f%%',
                                           startangle=90)
        ax6.set_title('选手行业分布', fontsize=14)
    else:
        ax6.text(0.5, 0.5, '无行业数据\n或数据不足',
                 ha='center', va='center', fontsize=12, transform=ax6.transAxes)
        ax6.set_title('行业分布', fontsize=14)

    plt.suptitle(f'《与星共舞》投票机制分析 - 赛季{season}第{week}周', fontsize=16, y=1.02)
    plt.tight_layout()

    return fig


# 6. 主程序
def main():
    print("=" * 70)
    print("基于逆向优化与贝叶斯推断的《与星共舞》投票机制公平性建模")
    print("=" * 70)

    # 加载外部数据
    print("\n1. 数据加载阶段")
    print("-" * 40)

    df = load_external_data()

    if df is None:
        print("无法加载数据，程序退出")
        return

    # 数据预处理
    print("\n2. 数据预处理阶段")
    print("-" * 40)
    df_processed = preprocess_data(df)

    if df_processed is None:
        print("数据预处理失败，程序退出")
        return

    # 显示数据基本信息
    print("\n3. 数据基本信息")
    print("-" * 40)

    # 显示可用的赛季
    available_seasons = sorted(df_processed['season'].dropna().unique())
    print(f"可用的赛季: {available_seasons}")

    # 选择赛季（使用第一个可用的赛季）
    selected_season = available_seasons[0] if len(available_seasons) > 0 else 1

    # 获取该赛季的可用周数
    season_weeks = sorted(df_processed[df_processed['season'] == selected_season]['week'].dropna().unique())
    print(f"赛季 {selected_season} 的可用周数: {season_weeks}")

    if len(season_weeks) == 0:
        print(f"赛季 {selected_season} 无可用周数数据")
        return

    # 选择要分析的周数（使用中间周数）
    if len(season_weeks) >= 3:
        selected_week = season_weeks[len(season_weeks) // 2]  # 中间周
    else:
        selected_week = season_weeks[0]

    print(f"\n选择分析数据: 赛季 {selected_season}, 第 {selected_week} 周")

    # 提取本周数据
    week_data = df_processed[
        (df_processed['season'] == selected_season) &
        (df_processed['week'] == selected_week)
        ].copy().reset_index(drop=True)

    if len(week_data) == 0:
        print(f"赛季 {selected_season} 第 {selected_week} 周无数据")
        # 尝试其他周
        for week in reversed(season_weeks):
            week_data = df_processed[
                (df_processed['season'] == selected_season) &
                (df_processed['week'] == week)
                ].copy().reset_index(drop=True)
            if len(week_data) > 0:
                selected_week = week
                print(f"改用第 {selected_week} 周")
                break

    print(f"本周选手数: {len(week_data)}")
    print(f"选手名单: {', '.join(week_data['celebrity'].astype(str).tolist())}")

    # 提取评委分数和淘汰情况
    judge_scores = week_data['judge_score'].values
    eliminated = week_data['eliminated'].values

    print(f"\n评委分数统计:")
    print(f"  最小值: {judge_scores.min():.1f}")
    print(f"  最大值: {judge_scores.max():.1f}")
    print(f"  平均值: {judge_scores.mean():.1f}")
    print(f"  淘汰选手数: {eliminated.sum()}")

    # 逆向优化估计
    print("\n4. 逆向优化估计观众投票份额")
    print("-" * 40)
    vote_shares = reconstruct_votes_percentage(judge_scores, eliminated)
    week_data['estimated_vote_share'] = vote_shares

    # 计算综合得分
    judge_percentage = judge_scores / judge_scores.sum()
    week_data['combined_score'] = 0.5 * judge_percentage + 0.5 * vote_shares

    # MCMC采样
    print("\n5. MCMC采样分析")
    print("-" * 40)
    if len(week_data) > 1:
        samples = mcmc_sampling(judge_scores, eliminated, iterations=1000)
        mean_vote_shares = samples.mean(axis=0)
        week_data['mcmc_vote_share_mean'] = mean_vote_shares

        # 计算置信区间
        ci_lower = np.percentile(samples, 2.5, axis=0)
        ci_upper = np.percentile(samples, 97.5, axis=0)
        week_data['vote_share_ci_lower'] = ci_lower
        week_data['vote_share_ci_upper'] = ci_upper
    else:
        print("选手数不足，跳过MCMC采样")
        week_data['mcmc_vote_share_mean'] = vote_shares
        week_data['vote_share_ci_lower'] = vote_shares
        week_data['vote_share_ci_upper'] = vote_shares

    # 输出结果
    print("\n6. 结果展示")
    print("-" * 40)
    print(f"赛季 {selected_season} 第 {selected_week} 周分析结果:")
    print("=" * 90)

    # 按综合得分排序
    week_data_sorted = week_data.sort_values('combined_score', ascending=False)

    print(f"{'排名':<4} {'选手':<20} {'评委分':<8} {'估计投票%':<10} {'综合得分%':<12} {'状态':<8} {'95%置信区间':<20}")
    print("-" * 90)

    for i, row in week_data_sorted.iterrows():
        rank = i + 1
        celebrity = str(row['celebrity'])[:18] + "..." if len(str(row['celebrity'])) > 18 else str(row['celebrity'])
        status = "淘汰" if row['eliminated'] == 1 else "晋级"
        ci_str = f"[{row['vote_share_ci_lower'] * 100:.1f}%, {row['vote_share_ci_upper'] * 100:.1f}%]"

        print(f"{rank:<4} {celebrity:<20} {row['judge_score']:<8.1f} "
              f"{row['estimated_vote_share'] * 100:<10.1f} {row['combined_score'] * 100:<12.1f} "
              f"{status:<8} {ci_str:<20}")

    # 可视化
    print("\n7. 可视化结果")
    print("-" * 40)

    fig = visualize_results(week_data, selected_season, selected_week)

    # 保存图表
    output_file = f'DWTS_Analysis_Season{selected_season}_Week{selected_week}.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"图表已保存为: {output_file}")

    # 保存结果到CSV
    output_csv = f'DWTS_Results_Season{selected_season}_Week{selected_week}.csv'
    week_data.to_csv(output_csv, index=False)
    print(f"详细结果已保存为: {output_csv}")

    # 保存转换后的长格式数据
    output_all_csv = f'DWTS_Processed_Data.csv'
    df_processed.to_csv(output_all_csv, index=False)
    print(f"全部处理后的数据已保存为: {output_all_csv}")

    plt.show()

    print("\n分析完成！")


# 7. 高级分析函数（可选）
def advanced_analysis(df_processed):
    """
    进行更高级的分析，如多个赛季的比较
    """
    print("\n=== 高级分析 ===")

    # 按赛季分组分析
    if 'season' in df_processed.columns and 'week' in df_processed.columns:
        seasons = df_processed['season'].unique()

        print(f"共有 {len(seasons)} 个赛季的数据")

        # 计算每个赛季的平均评委分
        season_stats = df_processed.groupby('season').agg({
            'judge_score': ['mean', 'std', 'min', 'max'],
            'celebrity': 'count'
        }).round(2)

        season_stats.columns = ['平均评委分', '标准差', '最低分', '最高分', '数据点数']

        print("\n各赛季统计数据:")
        print(season_stats)

        # 可视化赛季比较
        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        season_stats['平均评委分'].plot(kind='bar', color='skyblue')
        plt.title('各赛季平均评委分')
        plt.xlabel('赛季')
        plt.ylabel('平均评委分')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        df_processed.boxplot(column='judge_score', by='season', grid=False)
        plt.title('各赛季评委分分布')
        plt.xlabel('赛季')
        plt.ylabel('评委分数')
        plt.suptitle('')
        plt.xticks(rotation=45)

        plt.tight_layout()
        plt.savefig('Season_Comparison.png', dpi=150, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    main()
