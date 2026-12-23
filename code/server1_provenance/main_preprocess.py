import os
from feature_extraction import read_and_extract_features, char_features
from multiprocessing import Pool
import pandas as pd

# from gmcmc import feature_selection

# path
PATH_DATA = 'data/'
PATH_OUTPUT = 'output/'
PATH_PRO = 'process/'
PATH_TRACE = f'{PATH_PRO}trace/'
PATH_ESTIMATES = f'{PATH_OUTPUT}estimates/'
PATH_D_TRACE = f'{PATH_OUTPUT}d_trace/'
PLAYED = 'Played_(0/1)'
PRICE = 'price'
CID = 'characterid'
PLAY = 'Played_(0/1)'

debug = False
nrows = None
if debug:
    nrows = 10000


def format_explaining_variables(variable_policy):
    var = variable_policy.index
    return [list(var[variable_policy[i]]) for i in variable_policy]


def extract_all_features():
    files = os.listdir(f'{PATH_PRO}factors/factor_data/')
    files = [i for i in files if 'left' in i]
    n_p = min(os.cpu_count(), len(files))
    p = Pool(n_p)
    for i_f in files:
        p.apply_async(read_and_extract_features, kwds={
            'file': f'{PATH_DATA}{i_f}',
            'file_topics': f'{PATH_PRO}factors/factor_data/{i_f}',
            'output_path': f'{PATH_PRO}features_with_topics/{i_f}',
            'nrows': nrows
        })
    p.close()
    p.join()

#
# def merge_topics_files_all(file=f'{PATH_PRO}topics/'):
#     files = os.listdir(file)
#     n_p = min(os.cpu_count(), len(files))
#     p = Pool(n_p)
#     for i_f in files:
#         p.apply_async(merge_topics_files, kwds={
#             'file_feature': f'{PATH_PRO}{i_f}',
#             'file_topics': f'{PATH_PRO}topics/{i_f}',
#             'output_path': f'{PATH_PRO}features_with_topics/{i_f}',
#             'nrows': nrows
#         })
#     p.close()
#     p.join()


def feature_correlation_all():
    files = [i for i in os.listdir(PATH_PRO) if i.endswith('.csv')]
    p = Pool(os.cpu_count())
    for i_f in files:
        p.apply_async(feature_correlation, kwds={'file': i_f})
    p.close()
    p.join()


def feature_correlation_action(file='other data/action_n.csv'):
    d = pd.read_csv(file)
    d = d.pivot_table('action_num', [CID, 'date'], 'actiontype')
    d.fillna(0, inplace=True)
    cor = d.corr()
    cor.to_csv(f"{PATH_OUTPUT}corr_action.csv", index=True)


def feature_correlation(file='mean-left-hand-0-item-count.csv'):
    print(f'calculating correlation of features of {file}')
    d = pd.read_csv(f"{PATH_PRO}{file}")

    top_n = [0.05, 0.3]
    top_n = [int(i * d.shape[0]) for i in top_n]

    id_records = d.groupby(CID)['total_records_3d'].sum()
    id_records.sort_values(inplace=True, ascending=False)
    id_records = pd.DataFrame(id_records.index[top_n[0]:top_n[1]], columns=[CID])
    d_top = id_records.merge(d)
    d_played = d[d[PLAY] == 1]
    d_top_played = d_top[d_top[PLAYED] == 1]

    corrs = []
    for i_d, i_f in zip([d, d_top, d_played, d_top_played],
                        ['all', 'top5_30', 'played', 'top5_30_and_played']):
        i_corr = i_d.corr()
        i_corr['samples'] = i_f
        i_corr.reset_index(inplace=True)
        corrs.append(i_corr)
    corrs = pd.concat(corrs, 0)
    corrs['dataset'] = file
    corrs.to_csv(f"{PATH_PRO}corr/{file}", index=False)


def merge_corr(path_corr=f"{PATH_PRO}corr/"):
    files = [pd.read_csv(f"{path_corr}{i}") for i in os.listdir(path_corr) if i.endswith('.csv')]
    corrs = pd.concat(files, 0, ignore_index=True)
    corrs.to_csv(f"{PATH_OUTPUT}corr.csv")


if __name__ == '__main__':
    extract_all_features()
    char_features()
    feature_correlation_all()
    merge_corr()
    # merge_topics_files_all()
    pass
