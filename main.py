import pandas as pd
import numpy as np
import os
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

current_dir = os.path.dirname(os.path.abspath(__file__))

df_prol = pd.read_csv(os.path.join(current_dir, 'prolongations.csv'), sep=',', quotechar='"', engine='python')
df_fin = pd.read_csv(os.path.join(current_dir, 'financial_data.csv'), sep=',', quotechar='"', engine='python')

df_prol['AM'] = df_prol['AM'].str.strip()
df_prol['id'] = df_prol['id'].astype(str).str.strip()
df_fin['id'] = df_fin['id'].astype(str).str.strip()

target_months = [
    'Ноябрь 2022', 'Декабрь 2022', 'Январь 2023', 'Февраль 2023', 
    'Март 2023', 'Апрель 2023', 'Май 2023', 'Июнь 2023', 
    'Июль 2023', 'Август 2023', 'Сентябрь 2023', 'Октябрь 2023', 
    'Ноябрь 2023', 'Декабрь 2023', 'Январь 2024', 'Февраль 2024'
]

def parse_value(val):
    if pd.isna(val):
        return '0', 0.0
    val_str = str(val).lower().strip().replace('\xa0', '').replace(' ', '')
    if 'стоп' in val_str or 'end' in val_str:
        return 'stop', 0.0
    if 'в ноль' in val_str or 'вноль' in val_str:
        return 'zero', 0.0
    try:
        num = float(val_str.replace(',', '.'))
        return 'money', num
    except:
        return '0', 0.0

project_data = {}
for idx, row in df_fin.iterrows():
    pid = row['id']
    if pid not in project_data:
        project_data[pid] = {}
    for month in target_months:
        if month in row:
            status, amount = parse_value(row[month])
            if month not in project_data[pid]:
                project_data[pid][month] = {'status': status, 'amount': amount}
            else:
                old = project_data[pid][month]
                if status == 'stop' or old['status'] == 'stop':
                    project_data[pid][month] = {'status': 'stop', 'amount': 0.0}
                elif status == 'money' or old['status'] == 'money':
                    new_amt = (amount if status == 'money' else 0.0) + (old['amount'] if old['status'] == 'money' else 0.0)
                    project_data[pid][month] = {'status': 'money', 'amount': new_amt}
                elif status == 'zero' or old['status'] == 'zero':
                    project_data[pid][month] = {'status': 'zero', 'amount': 0.0}

df_fin_clean_rows = []
for pid, months_data in project_data.items():
    row_dict = {'id': pid}
    for month in target_months:
        if month in months_data:
            m_info = months_data[month]
            if m_info['status'] == 'stop':
                row_dict[month] = 'stop'
            elif m_info['status'] == 'zero':
                row_dict[month] = 'zero'
            else:
                row_dict[month] = m_info['amount']
        else:
            row_dict[month] = 0.0
    df_fin_clean_rows.append(row_dict)

df_fin_clean = pd.DataFrame(df_fin_clean_rows)

for i, month in enumerate(target_months):
    if i == 0:
        continue
    prev_month = target_months[i-1]
    mask_zero = df_fin_clean[month] == 'zero'
    if mask_zero.any():
        df_fin_clean.loc[mask_zero, month] = df_fin_clean.loc[mask_zero, prev_month].apply(
            lambda x: x if isinstance(x, (int, float)) else 0.0
        )

for month in target_months:
    df_fin_clean[month] = df_fin_clean[month].apply(
        lambda x: 0.0 if x in ['stop', 'zero'] else float(x)
    )

df_master = pd.merge(df_prol, df_fin_clean, on='id', how='left')
df_master['month_norm'] = df_master['month'].str.lower().str.strip()

for idx, row in df_master.iterrows():
    end_month = row['month_norm']
    month_map = {m.lower(): m for m in target_months}
    end_month_full = month_map.get(end_month, None)
    if end_month_full is None:
        continue
    end_idx = target_months.index(end_month_full)
    has_stop = False
    for i in range(end_idx + 1):
        m = target_months[i]
        val = row[m]
        if val == 'stop':
            has_stop = True
            break
    if has_stop:
        for m in target_months:
            df_master.at[idx, m] = 0.0

for month in target_months:
    df_master[month] = df_master[month].apply(lambda x: 0.0 if isinstance(x, str) else float(x))

output_months = [
    'Март 2023', 'Апрель 2023', 'Май 2023', 'Июнь 2023', 
    'Июль 2023', 'Август 2023', 'Сентябрь 2023', 'Октябрь 2023', 
    'Ноябрь 2023', 'Декабрь 2023'
]

results = []
for i, curr_m in enumerate(target_months):
    if curr_m not in output_months:
        continue
    if i < 2:
        continue
    prev_m = target_months[i-1]
    prev2_m = target_months[i-2]
    
    for am in df_master['AM'].dropna().unique():
        df_am = df_master[df_master['AM'] == am]
        
        k1_df = df_am[df_am['month_norm'] == prev_m.lower()]
        base_k1 = k1_df[prev_m].sum()
        prol_k1 = k1_df[curr_m].sum()
        k1_val = prol_k1 / base_k1 if base_k1 > 0 else None
        
        k2_df = df_am[(df_am['month_norm'] == prev2_m.lower()) & (df_am[prev_m] == 0)]
        base_k2 = k2_df[prev2_m].sum()
        prol_k2 = k2_df[curr_m].sum()
        k2_val = prol_k2 / base_k2 if base_k2 > 0 else None
        
        if k1_val is not None or k2_val is not None:
            results.append({
                'Месяц': curr_m,
                'Менеджер': am,
                'K1': k1_val if k1_val is not None else None,
                'K2': k2_val if k2_val is not None else None
            })

df_results = pd.DataFrame(results)

pivot_k1 = df_results.pivot_table(index='Менеджер', columns='Месяц', values='K1', fill_value=0).reindex(columns=output_months, fill_value=0)
pivot_k2 = df_results.pivot_table(index='Менеджер', columns='Месяц', values='K2', fill_value=0).reindex(columns=output_months, fill_value=0)

yearly_k1 = df_results.groupby('Менеджер')['K1'].apply(lambda x: x[x > 0].mean() if (x > 0).any() else 0)
yearly_k2 = df_results.groupby('Менеджер')['K2'].apply(lambda x: x[x > 0].mean() if (x > 0).any() else 0)

df_yearly = pd.DataFrame({
    'Менеджер': yearly_k1.index,
    'K1_год': yearly_k1.values,
    'K2_год': yearly_k2.values
})

dept_k1 = df_results[df_results['K1'] > 0]['K1'].mean()
dept_k2 = df_results[df_results['K2'] > 0]['K2'].mean()
dept_row = pd.DataFrame([{'Менеджер': 'ВСЕГО ПО ОТДЕЛУ', 'K1_год': dept_k1, 'K2_год': dept_k2}])
df_yearly = pd.concat([df_yearly, dept_row], ignore_index=True)

def replace_zeros_with_empty(df):
    return df.map(lambda x: "" if (isinstance(x, (int, float)) and x == 0) else x)

pivot_k1_display = replace_zeros_with_empty(pivot_k1)
pivot_k2_display = replace_zeros_with_empty(pivot_k2)
df_yearly_display = replace_zeros_with_empty(df_yearly)

df_results_display = df_results.copy()
df_results_display['K1'] = df_results_display['K1'].apply(lambda x: "" if (x is not None and x == 0) else x)
df_results_display['K2'] = df_results_display['K2'].apply(lambda x: "" if (x is not None and x == 0) else x)

with pd.ExcelWriter('Аналитический_отчет_Афоничева.xlsx', engine='openpyxl') as writer:
    pivot_k1_display.to_excel(writer, sheet_name='Коэффициент К1')
    pivot_k2_display.to_excel(writer, sheet_name='Коэффициент К2')
    df_results_display.to_excel(writer, sheet_name='База расчетов', index=False)
    df_yearly_display.to_excel(writer, sheet_name='Итоги за год', index=False)
    
    for sheet_name in ['Коэффициент К1', 'Коэффициент К2', 'Итоги за год']:
        ws = writer.sheets[sheet_name]
        for row in ws.iter_rows(min_row=2, min_col=2):
            for cell in row:
                if cell.value is not None and isinstance(cell.value, (int, float)):
                    cell.number_format = '0.00%'
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 20
    
    ws_base = writer.sheets['База расчетов']
    for row in ws_base.iter_rows(min_row=2, min_col=3):
        for cell in row:
            if cell.value is not None and isinstance(cell.value, (int, float)):
                cell.number_format = '0.00%'
        for col in ws_base.columns:
            ws_base.column_dimensions[col[0].column_letter].width = 18
    
    ws_k1 = writer.sheets['Коэффициент К1']
    ws_k1.cell(row=1, column=1, value='Коэффициент пролонгации К1 (пролонгация в первый месяц)')
    ws_k1.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(output_months)+1)
    
    ws_k2 = writer.sheets['Коэффициент К2']
    ws_k2.cell(row=1, column=1, value='Коэффициент пролонгации К2 (пролонгация во второй месяц)')
    ws_k2.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(output_months)+1)

