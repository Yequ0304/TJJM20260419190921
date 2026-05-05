# -*- coding: utf-8 -*-
"""
Created on Sat May  2 01:55:55 2026

@author: admin
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# 设置清洗后数据目录
cleaned_dir = r"D:\aaaaa52\individually_cleaned"
print(f"从目录加载数据: {cleaned_dir}")

# 检查目录中的文件
if os.path.exists(cleaned_dir):
    files = os.listdir(cleaned_dir)
    csv_files = [f for f in files if f.endswith('.csv')]
    print(f"找到 {len(csv_files)} 个清洗后的CSV文件:")
    for file in csv_files:
        print(f"  - {file}")
else:
    print(f"目录不存在: {cleaned_dir}")
    # 如果是其他路径，请修改
    cleaned_dir = input("请输入清洗后数据的正确路径: ")

# 加载所有清洗后的数据文件
data_dict = {}

for file in csv_files:
    filepath = os.path.join(cleaned_dir, file)
    try:
        # 尝试用不同编码读取
        for encoding in ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']:
            try:
                df = pd.read_csv(filepath, encoding=encoding, low_memory=False)
                print(f"成功加载: {file} (编码: {encoding}) - 形状: {df.shape}")
                
                # 根据文件名存储
                if '个人核心信息' in file:
                    data_dict['personal'] = df
                elif '个人教育' in file:
                    data_dict['education'] = df
                elif '个人就业' in file:
                    data_dict['employment'] = df
                elif '个人收入' in file:
                    data_dict['income'] = df
                elif '体检及慢性病' in file or '慢性病诊疗' in file:
                    data_dict['medical_exam'] = df
                elif '城市化指数' in file:
                    data_dict['urbanization'] = df
                elif '膳食营养' in file or 'diet' in file.lower():
                    data_dict['diet'] = df
                elif '就医行为' in file or '医疗负担' in file:
                    data_dict['healthcare'] = df
                elif '家庭关系' in file:
                    data_dict['family'] = df
                else:
                    data_dict[file] = df
                break
            except:
                continue
    except Exception as e:
        print(f"加载 {file} 失败: {e}")

print(f"\n已加载 {len(data_dict)} 个数据集")
for key, df in data_dict.items():
    print(f"  {key}: {df.shape}")
    
# 1. 检查个人核心信息
if 'personal' in data_dict:
    print("个人核心信息数据列:")
    print(list(data_dict['personal'].columns))
    
    # 检查ID列
    id_cols = [col for col in data_dict['personal'].columns if 'id' in col.lower() or 'ID' in col]
    print(f"可能的ID列: {id_cols}")
    
    # 检查性别
    gender_cols = [col for col in data_dict['personal'].columns if 'gender' in col.lower() or '性别' in col]
    print(f"性别列: {gender_cols}")
    
    # 检查出生年份
    birth_cols = [col for col in data_dict['personal'].columns if 'birth' in col.lower() or '出生' in col or 'dob' in col.upper()]
    print(f"出生年份列: {birth_cols}")
    
    print()

# 2. 检查教育数据
if 'education' in data_dict:
    print("教育数据列:")
    print(list(data_dict['education'].columns))
    
    # 检查教育年限
    edu_years_cols = [col for col in data_dict['education'].columns if 'education' in col.lower() or '教育' in col or '年限' in col]
    print(f"教育年限列: {edu_years_cols}")
    print()

# 3. 检查体检数据
if 'medical_exam' in data_dict:
    print("体检数据列:")
    print(list(data_dict['medical_exam'].columns))
    
    # 检查血压相关列
    bp_cols = [col for col in data_dict['medical_exam'].columns if 'SYSTOL' in col.upper() or 'DIASTOL' in col.upper() or '血压' in col or 'systol' in col.lower() or 'diastol' in col.lower()]
    print(f"血压相关列: {bp_cols}")
    
    # 检查高血压诊断
    hyper_dx_cols = [col for col in data_dict['medical_exam'].columns if '高血压' in col or 'hyper' in col.lower()]
    print(f"高血压诊断列: {hyper_dx_cols}")
    
    # 检查高血压药物
    hyper_med_cols = [col for col in data_dict['medical_exam'].columns if '降压药' in col or 'medication' in col.lower()]
    print(f"高血压药物列: {hyper_med_cols}")
    print()

# 4. 检查收入数据
if 'income' in data_dict:
    print("收入数据列:")
    print(list(data_dict['income'].columns))
    
    # 检查收入列
    income_cols = [col for col in data_dict['income'].columns if 'income' in col.lower() or '收入' in col or '工资' in col]
    print(f"收入相关列: {income_cols}")
    print()

# 5. 检查城市化数据
if 'urbanization' in data_dict:
    print("城市化数据列:")
    print(list(data_dict['urbanization'].columns))
    
    # 检查城乡变量
    urban_cols = [col for col in data_dict['urbanization'].columns if 'urban' in col.lower() or '城乡' in col or 'T2' in col]
    print(f"城乡相关列: {urban_cols}")
    print()
    
def standardize_dataset(df, dataset_name):
    """标准化数据集，统一ID和关键变量名"""
    df_clean = df.copy()
    
    # 记录原始列名
    original_cols = df_clean.columns.tolist()
    
    # 标准化ID列名
    # 查找可能的ID列
    id_candidates = []
    for col in df_clean.columns:
        col_lower = col.lower()
        if ('idind' in col_lower or 
            'id_ind' in col_lower or 
            'individual' in col_lower and 'id' in col_lower or
            col == 'ID' or col == 'id'):
            id_candidates.append(col)
    
    # 如果有找到ID列，重命名为standard_id
    if id_candidates:
        # 优先使用'IDind'
        if 'IDind' in df_clean.columns:
            df_clean = df_clean.rename(columns={'IDind': 'individual_id'})
        elif 'Idind' in df_clean.columns:
            df_clean = df_clean.rename(columns={'Idind': 'individual_id'})
        elif 'individual_id' in df_clean.columns:
            pass  # 已经是正确的名字
        else:
            # 使用第一个找到的ID列
            df_clean = df_clean.rename(columns={id_candidates[0]: 'individual_id'})
    
    # 标准化wave列
    wave_candidates = []
    for col in df_clean.columns:
        col_lower = col.lower()
        if ('wave' in col_lower or 
            col == 'WAVE' or 
            '调查年份' in col or
            '年份' in col and '调查' in col):
            wave_candidates.append(col)
    
    if wave_candidates:
        if 'wave' in df_clean.columns:
            pass
        elif 'WAVE' in df_clean.columns:
            df_clean = df_clean.rename(columns={'WAVE': 'wave'})
        else:
            df_clean = df_clean.rename(columns={wave_candidates[0]: 'wave'})
    
    # 标准化城乡变量
    if 'T2' in df_clean.columns and 'urban_rural' not in df_clean.columns:
        df_clean['urban_rural'] = df_clean['T2']
    
    print(f"标准化 {dataset_name}: {len(original_cols)}列 -> {len(df_clean.columns)}列")
    if 'individual_id' in df_clean.columns:
        print(f"  ID列: individual_id")
    if 'wave' in df_clean.columns:
        print(f"  wave列: wave")
    
    return df_clean

# 标准化所有数据集
standardized_data = {}
for key, df in data_dict.items():
    standardized_data[key] = standardize_dataset(df, key)
    print()
    
def create_analysis_dataframe(standardized_data):
    """创建分析用的DataFrame，包含论文中定义的所有变量"""
    
    print("="*60)
    print("开始构建分析数据集")
    print("="*60)
    
    # 1. 从个人核心信息开始
    if 'personal' in standardized_data:
        df_analysis = standardized_data['personal'].copy()
        print(f"1. 从个人数据开始: {df_analysis.shape}")
        
        # 确保有ID列
        if 'individual_id' not in df_analysis.columns:
            print("错误: 个人数据没有individual_id列")
            return None
    else:
        print("错误: 没有个人数据")
        return None
    
    # 2. 合并教育数据
    if 'education' in standardized_data:
        df_edu = standardized_data['education'].copy()
        print(f"\n2. 合并教育数据: {df_edu.shape}")
        
        # 确定合并键
        merge_keys = ['individual_id']
        if 'wave' in df_analysis.columns and 'wave' in df_edu.columns:
            merge_keys.append('wave')
        
        # 合并
        df_analysis = pd.merge(
            df_analysis, 
            df_edu, 
            on=merge_keys, 
            how='left',
            suffixes=('', '_edu')
        )
        print(f"  合并后: {df_analysis.shape}")
        
        # 提取教育年限
        edu_years_cols = [col for col in df_analysis.columns if 'education_years' in col.lower() or '受教育年限' in col]
        if edu_years_cols:
            df_analysis['education_years'] = df_analysis[edu_years_cols[0]]
    
    # 3. 合并体检数据（包含血压、高血压诊断等关键变量）
    if 'medical_exam' in standardized_data:
        df_medical = standardized_data['medical_exam'].copy()
        print(f"\n3. 合并体检数据: {df_medical.shape}")
        
        # 确定合并键
        merge_keys = ['individual_id']
        if 'wave' in df_analysis.columns and 'wave' in df_medical.columns:
            merge_keys.append('wave')
        
        # 合并
        df_analysis = pd.merge(
            df_analysis, 
            df_medical, 
            on=merge_keys, 
            how='left',
            suffixes=('', '_med')
        )
        print(f"  合并后: {df_analysis.shape}")
        
        # 提取关键医疗变量
        # 血压变量
        bp_cols = {
            'systol1': [col for col in df_analysis.columns if 'SYSTOL1' in col],
            'systol2': [col for col in df_analysis.columns if 'SYSTOL2' in col],
            'systol3': [col for col in df_analysis.columns if 'SYSTOL3' in col],
            'diastol1': [col for col in df_analysis.columns if 'DIASTOL1' in col],
            'diastol2': [col for col in df_analysis.columns if 'DIASTOL2' in col],
            'diastol3': [col for col in df_analysis.columns if 'DIASTOL3' in col]
        }
        
        for bp_type, col_list in bp_cols.items():
            if col_list:
                df_analysis[bp_type] = df_analysis[col_list[0]]
        
        # 高血压诊断
        hyper_dx_cols = [col for col in df_analysis.columns if '高血压' in col and '诊断' in col]
        if hyper_dx_cols:
            df_analysis['hypertension_diagnosed'] = df_analysis[hyper_dx_cols[0]]
        
        # 高血压药物
        hyper_med_cols = [col for col in df_analysis.columns if '降压药' in col or ('高血压' in col and '药' in col)]
        if hyper_med_cols:
            df_analysis['hypertension_medication'] = df_analysis[hyper_med_cols[0]]
    
    # 4. 合并收入数据
    if 'income' in standardized_data:
        df_income = standardized_data['income'].copy()
        print(f"\n4. 合并收入数据: {df_income.shape}")
        
        # 确定合并键
        merge_keys = ['individual_id']
        if 'wave' in df_analysis.columns and 'wave' in df_income.columns:
            merge_keys.append('wave')
        
        # 合并
        df_analysis = pd.merge(
            df_analysis, 
            df_income, 
            on=merge_keys, 
            how='left',
            suffixes=('', '_inc')
        )
        print(f"  合并后: {df_analysis.shape}")
        
        # 提取收入变量
        income_cols = [col for col in df_analysis.columns if 'income' in col.lower() or '收入' in col or '工资' in col]
        if income_cols:
            df_analysis['income'] = df_analysis[income_cols[0]]
    
    # 5. 合并城市化数据
    if 'urbanization' in standardized_data:
        df_urban = standardized_data['urbanization'].copy()
        print(f"\n5. 合并城市化数据: {df_urban.shape}")
        
        # 注意：城市化数据通常是社区级别的，可能需要先合并到个人
        # 这里假设有community_id可以关联
        if 'community_id' in df_analysis.columns and 'community_id' in df_urban.columns:
            df_analysis = pd.merge(
                df_analysis,
                df_urban,
                on='community_id',
                how='left',
                suffixes=('', '_urb')
            )
            print(f"  合并后: {df_analysis.shape}")
    
    print(f"\n最终数据集形状: {df_analysis.shape}")
    return df_analysis

# 创建分析数据集
df = create_analysis_dataframe(standardized_data)

def create_paper_variables(df):
    """按照论文中的定义创建所有变量"""
    
    print("="*60)
    print("按照论文定义创建变量")
    print("="*60)
    
    df_analysis = df.copy()
    
    # 1. 计算平均血压
    # 收缩压
    systol_cols = [col for col in df_analysis.columns if 'systol' in col.lower() and col != 'avg_systolic']
    if len(systol_cols) >= 1:
        df_analysis['avg_systolic'] = df_analysis[systol_cols].mean(axis=1, skipna=True)
        print(f"创建 avg_systolic: 使用 {len(systol_cols)} 个收缩压测量值")
    
    # 舒张压
    diastol_cols = [col for col in df_analysis.columns if 'diastol' in col.lower() and col != 'avg_diastolic']
    if len(diastol_cols) >= 1:
        df_analysis['avg_diastolic'] = df_analysis[diastol_cols].mean(axis=1, skipna=True)
        print(f"创建 avg_diastolic: 使用 {len(diastol_cols)} 个舒张压测量值")
    
    # 2. 高血压状态 H_ijt (论文公式)
    # H_ijt = 1{avg_systolic ≥ 140 或 avg_diastolic ≥ 90 或 U22_ijt = 1}
    if 'avg_systolic' in df_analysis.columns and 'avg_diastolic' in df_analysis.columns:
        # 先通过血压测量值判断
        bp_condition = (df_analysis['avg_systolic'] >= 140) | (df_analysis['avg_diastolic'] >= 90)
        
        # 再通过医生诊断判断
        if 'hypertension_diagnosed' in df_analysis.columns:
            diagnosis_condition = (df_analysis['hypertension_diagnosed'] == 1)
        else:
            diagnosis_condition = pd.Series(False, index=df_analysis.index)
        
        df_analysis['H'] = (bp_condition | diagnosis_condition).astype(int)
        print(f"创建 H (高血压状态): {df_analysis['H'].sum()} 名高血压患者")
    
    # 3. 知晓变量 A_ijt (论文公式)
    # 仅在高血压患者中定义
    if 'H' in df_analysis.columns and 'hypertension_diagnosed' in df_analysis.columns:
        df_analysis['A'] = np.where(
            df_analysis['H'] == 1,
            np.where(df_analysis['hypertension_diagnosed'] == 1, 1, 0),
            np.nan
        )
        aware_count = df_analysis['A'].sum()
        hyper_count = df_analysis['H'].sum()
        if hyper_count > 0:
            aware_rate = aware_count / hyper_count * 100
            print(f"创建 A (知晓变量): {aware_count}/{hyper_count} 知晓 ({aware_rate:.1f}%)")
    
    # 4. 治疗变量 T_ijt (论文公式)
    # 仅在知晓者中定义
    if 'A' in df_analysis.columns and 'hypertension_medication' in df_analysis.columns:
        df_analysis['T'] = np.where(
            df_analysis['A'] == 1,
            np.where(df_analysis['hypertension_medication'] == 1, 1, 0),
            np.nan
        )
        treated_count = df_analysis['T'].sum()
        if aware_count > 0:
            treat_rate = treated_count / aware_count * 100
            print(f"创建 T (治疗变量): {treated_count}/{aware_count} 治疗 ({treat_rate:.1f}%)")
    
    # 5. 控制变量 C_ijt (论文公式)
    # 仅在治疗者中定义
    if 'T' in df_analysis.columns and 'avg_systolic' in df_analysis.columns and 'avg_diastolic' in df_analysis.columns:
        df_analysis['C'] = np.where(
            df_analysis['T'] == 1,
            ((df_analysis['avg_systolic'] < 140) & (df_analysis['avg_diastolic'] < 90)).astype(int),
            np.nan
        )
        controlled_count = df_analysis['C'].sum()
        if treated_count > 0:
            control_rate = controlled_count / treated_count * 100
            print(f"创建 C (控制变量): {controlled_count}/{treated_count} 控制 ({control_rate:.1f}%)")
    
    # 6. 城乡变量 Urban_ijt (论文公式)
    # Urban_ijt = 1 如果 T2_ijt = 1 (城市), 0 如果 T2_ijt = 2 (农村)
    if 'urban_rural' in df_analysis.columns:
        df_analysis['Urban'] = (df_analysis['urban_rural'] == 1).astype(int)
        urban_count = df_analysis['Urban'].sum()
        rural_count = len(df_analysis) - urban_count
        print(f"创建 Urban (城乡变量): {urban_count} 城市, {rural_count} 农村")
    
    # 7. 年龄变量 age_ijt
    if 'birth_year' in df_analysis.columns and 'wave' in df_analysis.columns:
        df_analysis['age'] = df_analysis['wave'] - df_analysis['birth_year']
        print(f"创建 age (年龄): 范围 {df_analysis['age'].min():.0f}-{df_analysis['age'].max():.0f} 岁")
    
    # 8. 性别变量 male_ijt (论文中1=男性, 0=女性)
    gender_cols = [col for col in df_analysis.columns if 'gender' in col.lower() or '性别' in col]
    if gender_cols:
        df_analysis['male'] = (df_analysis[gender_cols[0]] == 1).astype(int)
        male_count = df_analysis['male'].sum()
        female_count = len(df_analysis) - male_count
        print(f"创建 male (性别): {male_count} 男性, {female_count} 女性")
    
    # 9. 教育年限 edu_ijt
    if 'education_years' in df_analysis.columns:
        print(f"创建 edu (教育年限): 均值 {df_analysis['education_years'].mean():.1f} 年")
    
    # 10. 对数收入 lnincome_ijt
    if 'income' in df_analysis.columns:
        # 处理0和负值
        income_positive = df_analysis['income'].copy()
        income_positive[income_positive <= 0] = np.nan
        df_analysis['lnincome'] = np.log(income_positive + 1)
        print(f"创建 lnincome (对数收入)")
    
    # 11. BMI_ijt
    # 需要身高和体重数据
    height_cols = [col for col in df_analysis.columns if 'height' in col.lower() or '身高' in col]
    weight_cols = [col for col in df_analysis.columns if 'weight' in col.lower() or '体重' in col]
    
    if height_cols and weight_cols:
        height = df_analysis[height_cols[0]] / 100  # 转换为米
        weight = df_analysis[weight_cols[0]]
        df_analysis['BMI'] = weight / (height ** 2)
        print(f"创建 BMI: 均值 {df_analysis['BMI'].mean():.1f}")
    
    # 12. 合并症 comorb_ijt
    # 需要糖尿病、心肌梗死、中风等数据
    diab_cols = [col for col in df_analysis.columns if '糖尿病' in col or 'diabet' in col.lower()]
    mi_cols = [col for col in df_analysis.columns if '心肌梗死' in col or '心脏病' in col or 'heart' in col.lower()]
    stroke_cols = [col for col in df_analysis.columns if '中风' in col or '脑卒中' in col or 'stroke' in col.lower()]
    
    comorb_conditions = []
    if diab_cols:
        comorb_conditions.append(df_analysis[diab_cols[0]] == 1)
    if mi_cols:
        comorb_conditions.append(df_analysis[mi_cols[0]] == 1)
    if stroke_cols:
        comorb_conditions.append(df_analysis[stroke_cols[0]] == 1)
    
    if comorb_conditions:
        df_analysis['comorb'] = 0
        for condition in comorb_conditions:
            df_analysis['comorb'] = df_analysis['comorb'] | condition
        df_analysis['comorb'] = df_analysis['comorb'].astype(int)
        comorb_count = df_analysis['comorb'].sum()
        print(f"创建 comorb (合并症): {comorb_count} 人有合并症")
    
    print(f"\n变量创建完成，最终形状: {df_analysis.shape}")
    return df_analysis

# 创建论文变量
df_paper = create_paper_variables(df)


def create_three_stage_samples(df):
    """创建三阶段分析样本，按照论文定义"""
    
    print("="*60)
    print("创建三阶段分析样本")
    print("="*60)
    
    # 论文中定义的协变量列表
    covariates_paper = ['Urban', 'age', 'male', 'education_years', 'lnincome', 'BMI', 'comorb']
    
    # 检查哪些协变量存在
    existing_covariates = [cov for cov in covariates_paper if cov in df.columns]
    print(f"论文定义的协变量: {covariates_paper}")
    print(f"数据中存在的协变量: {existing_covariates}")
    
    # 1. 知晓阶段样本 S_A
    # S_A = {(i,j,t) | H_ijt = 1 且 age_ijt ≥ 18 且所有协变量非缺失}
    if 'H' in df.columns and 'age' in df.columns:
        # 高血压患者
        df_hypertensive = df[df['H'] == 1].copy()
        print(f"总高血压患者数: {len(df_hypertensive)}")
        
        # 年龄≥18岁
        df_adult_hyper = df_hypertensive[df_hypertensive['age'] >= 18].copy()
        print(f"成年高血压患者数: {len(df_adult_hyper)}")
        
        # 所有协变量非缺失
        required_cols = ['A'] + existing_covariates
        df_A = df_adult_hyper.dropna(subset=required_cols)
        print(f"知晓阶段有效样本 S_A: {len(df_A)}")
        
        # 计算知晓率
        aware_rate = df_A['A'].mean() * 100
        print(f"知晓率: {aware_rate:.1f}%")
    else:
        print("无法创建S_A: 缺少H或age变量")
        df_A = pd.DataFrame()
    
    # 2. 治疗阶段样本 S_T
    # S_T = {(i,j,t) ∈ S_A | A_ijt = 1 且 U24_ijt 非缺失}
    if len(df_A) > 0 and 'T' in df.columns:
        # 知晓者
        df_aware = df_A[df_A['A'] == 1].copy()
        print(f"\n知晓者数: {len(df_aware)}")
        
        # 治疗变量非缺失
        df_T = df_aware.dropna(subset=['T'])
        print(f"治疗阶段有效样本 S_T: {len(df_T)}")
        
        # 计算治疗率
        if len(df_aware) > 0:
            treat_rate = len(df_T[df_T['T'] == 1]) / len(df_aware) * 100
            print(f"治疗率: {treat_rate:.1f}%")
    else:
        print("无法创建S_T: 缺少A或T变量")
        df_T = pd.DataFrame()
    
    # 3. 控制阶段样本 S_C
    # S_C = {(i,j,t) ∈ S_T | T_ijt = 1 且当前血压测量值非缺失}
    if len(df_T) > 0 and 'C' in df.columns:
        # 治疗者
        df_treated = df_T[df_T['T'] == 1].copy()
        print(f"\n治疗者数: {len(df_treated)}")
        
        # 血压测量值非缺失
        bp_cols = [col for col in df.columns if 'avg_systolic' in col or 'avg_diastolic' in col]
        if bp_cols:
            df_C = df_treated.dropna(subset=bp_cols)
            print(f"控制阶段有效样本 S_C: {len(df_C)}")
            
            # 计算控制率
            if len(df_treated) > 0:
                control_rate = len(df_C[df_C['C'] == 1]) / len(df_treated) * 100
                print(f"控制率: {control_rate:.1f}%")
        else:
            print("无法创建S_C: 缺少血压测量值")
            df_C = pd.DataFrame()
    else:
        print("无法创建S_C: 缺少T或C变量")
        df_C = pd.DataFrame()
    
    print("\n" + "="*60)
    print("三阶段样本总结")
    print("="*60)
    print(f"知晓阶段样本 (S_A): {len(df_A)}")
    print(f"治疗阶段样本 (S_T): {len(df_T)}")
    print(f"控制阶段样本 (S_C): {len(df_C)}")
    
    return df_A, df_T, df_C

# 创建三阶段样本
df_A, df_T, df_C = create_three_stage_samples(df_paper)


# 保存完整数据集
output_dir = r"D:\aaaaa52\analysis_data"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 1. 保存完整分析数据集
full_data_path = os.path.join(output_dir, "full_analysis_data.csv")
df_paper.to_csv(full_data_path, index=False, encoding='utf-8-sig')
print(f"完整分析数据集已保存: {full_data_path}")

# 2. 保存三阶段样本
if len(df_A) > 0:
    stage_A_path = os.path.join(output_dir, "stage_A_awareness_sample.csv")
    df_A.to_csv(stage_A_path, index=False, encoding='utf-8-sig')
    print(f"知晓阶段样本已保存: {stage_A_path}")

if len(df_T) > 0:
    stage_T_path = os.path.join(output_dir, "stage_T_treatment_sample.csv")
    df_T.to_csv(stage_T_path, index=False, encoding='utf-8-sig')
    print(f"治疗阶段样本已保存: {stage_T_path}")

if len(df_C) > 0:
    stage_C_path = os.path.join(output_dir, "stage_C_control_sample.csv")
    df_C.to_csv(stage_C_path, index=False, encoding='utf-8-sig')
    print(f"控制阶段样本已保存: {stage_C_path}")

# 3. 保存变量列表
variables_info = []
for col in df_paper.columns:
    var_type = str(df_paper[col].dtype)
    missing = df_paper[col].isna().sum()
    missing_pct = missing / len(df_paper) * 100
    variables_info.append({
        '变量名': col,
        '类型': var_type,
        '缺失数': missing,
        '缺失率%': round(missing_pct, 1)
    })

variables_df = pd.DataFrame(variables_info)
variables_path = os.path.join(output_dir, "variables_info.csv")
variables_df.to_csv(variables_path, index=False, encoding='utf-8-sig')
print(f"变量信息已保存: {variables_path}")

print("\n" + "="*60)
print("数据准备完成！")
print("="*60)
print("现在您可以运行论文中的统计模型了。")
print("使用以下数据集:")
print(f"  1. 完整数据集: {full_data_path}")
print(f"  2. 知晓阶段样本: stage_A_awareness_sample.csv")
print(f"  3. 治疗阶段样本: stage_T_treatment_sample.csv")
print(f"  4. 控制阶段样本: stage_C_control_sample.csv")

# 运行论文中的统计模型
import statsmodels.api as sm
import statsmodels.formula.api as smf

print("="*60)
print("运行论文统计模型")
print("="*60)

# 1. 单阶段Logistic回归模型
print("\n1. 单阶段Logistic回归模型")
print("-"*40)

# 定义协变量公式
covariates_formula = "Urban + age + male + education_years + lnincome + BMI + comorb"

# 检查哪些协变量在数据中
available_covariates = []
for cov in ['Urban', 'age', 'male', 'education_years', 'lnincome', 'BMI', 'comorb']:
    if cov in df_A.columns and not df_A[cov].isna().all():
        available_covariates.append(cov)

if available_covariates:
    formula = " + ".join(available_covariates)
    
    # 知晓阶段模型
    if len(df_A) > 0 and 'A' in df_A.columns:
        print("\nA) 知晓阶段模型")
        try:
            logit_A = smf.logit(f'A ~ {formula}', data=df_A).fit(disp=False)
            print(logit_A.summary().tables[1])
            
            # 计算OR
            or_urban = np.exp(logit_A.params.get('Urban', 0))
            print(f"城乡OR值: {or_urban:.3f}")
        except Exception as e:
            print(f"知晓阶段模型拟合失败: {e}")
    
    # 治疗阶段模型
    if len(df_T) > 0 and 'T' in df_T.columns:
        print("\nB) 治疗阶段模型")
        try:
            logit_T = smf.logit(f'T ~ {formula}', data=df_T).fit(disp=False)
            print(logit_T.summary().tables[1])
            
            # 计算OR
            or_urban = np.exp(logit_T.params.get('Urban', 0))
            print(f"城乡OR值: {or_urban:.3f}")
        except Exception as e:
            print(f"治疗阶段模型拟合失败: {e}")
    
    # 控制阶段模型
    if len(df_C) > 0 and 'C' in df_C.columns:
        print("\nC) 控制阶段模型")
        try:
            logit_C = smf.logit(f'C ~ {formula}', data=df_C).fit(disp=False)
            print(logit_C.summary().tables[1])
            
            # 计算OR
            or_urban = np.exp(logit_C.params.get('Urban', 0))
            print(f"城乡OR值: {or_urban:.3f}")
        except Exception as e:
            print(f"控制阶段模型拟合失败: {e}")
else:
    print("没有足够的协变量进行分析")

# 2. 序贯Logit模型（在Python中就是分别运行上面三个模型）
print("\n\n2. 序贯Logit模型")
print("-"*40)
print("在Python中，序贯Logit模型等价于分别运行上述三个Logistic回归。")
print("结果解释时需要考虑三个阶段的条件性。")

# 3. 多层次模型（需要社区ID）
if 'community_id' in df_A.columns:
    print("\n\n3. 多层次模型（需要安装statsmodels的混合线性模型）")
    print("-"*40)
    
    # 使用statsmodels的混合线性模型
    # 注意：statsmodels对二项混合模型支持有限，可能需要使用其他包
    
    print("由于statsmodels对二项混合模型支持有限，建议使用R的lme4包。")
    print("以下为R代码示例:")
    
    r_code = """
    # R代码用于多层次Logistic回归
    library(lme4)
    
    # 知晓阶段
    model_A <- glmer(A ~ Urban + age + male + education_years + lnincome + BMI + comorb + 
                     (1 | community_id),
                     data = df_A, family = binomial)
    summary(model_A)
    
    # 治疗阶段
    model_T <- glmer(T ~ Urban + age + male + education_years + lnincome + BMI + comorb + 
                     (1 | community_id),
                     data = df_T, family = binomial)
    summary(model_T)
    
    # 控制阶段
    model_C <- glmer(C ~ Urban + age + male + education_years + lnincome + BMI + comorb + 
                     (1 | community_id),
                     data = df_C, family = binomial)
    summary(model_C)
    """
    
    print(r_code)
else:
    print("无法运行多层次模型: 缺少community_id变量")

print("\n" + "="*60)
print("模型运行完成！")
print("="*60)