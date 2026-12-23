import pandas as pd
import numpy as np
from sklearn.decomposition import FactorAnalysis
import os

np.random.seed(123)
# path of input and output
DATA = 'data/'  # path of data
OUT = 'results/'  # path of output/results

# labels of variables
ID = 'Pop ID'  # player id
CID = 'characterid'
PID = 'pt_id'
T = 'Day'  # time: day
T2 = 'Day ID'
P = 'Played (0/1)'  # 01 variable indicates whether played
Y = 'price'
DATE = 'date'
# hyperparameters
n_min_records = 1  # the minimal required number of records for including an individual
ACTIONS = ['PVE 1', 'SkillChange', 'FriendMake', 'Trade', 'PVP', 'GuildJoin']


def replace_date_by_day(d):
    if T not in d:
        d[T] = d[T2] - d[T2].min()
        d[DATE] = d[T2]
        d.pop(T2)
    else:
        d[DATE] = d[T]
        t = d[T].astype(np.datetime64)
        d[T] = (t - t.min()).dt.days


def read_raw_data(path, nrows=None, filter_min=True):
    '''
    read data
    :param path: the path of data file
    :return: data frame
    '''
    print(f'reading data: {path}')
    d = pd.read_csv(path, nrows=nrows)
    replace_date_by_day(d)

    # filter id: records > n_min_day
    if filter_min:
        dn = d.groupby(ID)[T].count()
        dn = dn[dn >= n_min_records]
        dn = dn.reset_index()  # convert into dataframe for merging
        dn.drop(T, 1, inplace=True)
        d = dn.merge(d, 'left')
        d.sort_values([ID, T], inplace=True)

    if P not in d:
        d[P] = 1

    d = d[d[T] >= 9]
    d[T] -= d[T].min()
    return d


def feature_engineering(d, topic_key='PCA'):
    d_fatigue = pd.read_csv('other data/fatigue_out.csv')
    d_fatigue['fatigue_exhausted'] = 1
    d = d.merge(d_fatigue, 'left')

    d_login = pd.read_csv('other data/login.csv')
    d = d.merge(d_login, 'left')

    # raw action
    d_action = pd.read_csv('other data/action_table.csv')
    d_action['PVE 1'] = d_action['PVE']
    raw_actions = [f'raw_{i}' for i in ACTIONS]
    raw_d_n = d_action[ACTIONS].set_axis(raw_actions, 1)
    d_action = pd.concat([d_action[[CID, DATE]], raw_d_n], 1)
    d = d.merge(d_action, 'left')
    d.fillna(0, inplace=True)

    # pve party size
    d_pve = pd.read_csv('process/other data/pve_party_size.csv')
    d = d.merge(d_pve, 'left')
    for i in ['pve_party_max', 'pve_party_mean', 'pve_party_size_sum']:
        d[i] = d[i].fillna(1)
    for i in ['team_rate', 'team_n']:
        d[i] = d[i].fillna(0)

    # id index
    ids = d[[CID]].drop_duplicates().reset_index(drop=True)
    ids.sort_values(by=CID, inplace=True)

    # n topic
    topic_names = [i for i in d.keys() if topic_key in i]
    print(f'topic names in the dataset: {topic_names}')

    last_days = [7]
    ds = []
    t0, t2 = d[T].min(), d[T].max()
    for i_t in range(t0 + np.max(last_days), t2 + 1):
        print(f'creating features at {i_t}')
        d_previous = d[d[T] < i_t]
        d_new = []

        # previous date
        for i_last in last_days:
            i_last_t = i_t - i_last
            i_d_last = d_previous[d_previous[T] >= i_last_t]
            i_group = i_d_last.groupby(CID)

            i_play = i_group[P].sum().rename(f'total_play_time_{i_last}d')
            i_record = i_group[ACTIONS].sum().sum(1).rename(f'total_records_{i_last}d')
            i_purchase = i_group['Number of Purchases'].sum().rename(f'total_num_purchases_{i_last}d')
            i_fatigue = i_group['fatigue_exhausted'].sum().rename(f'total_num_fatigue_exhausted_{i_last}d')
            i_login = i_group['login_num'].sum().rename(f'total_num_login_{i_last}d')
            i_topic = [i_group[i_topic].sum().rename(f'{i_topic}_{i_last}d') for i_topic in topic_names]

            i_hedonic = i_group['cashamount_hed'].sum().rename(f'cashamount_hed_{i_last}d')
            i_pvemax = i_group['pve_party_max'].max().rename(f'pve_party_max_{i_last}d')
            i_pvemean = i_group['pve_party_mean'].mean().rename(f'pve_party_mean_{i_last}d')
            i_size = i_group['pve_party_size_sum'].sum().rename(f'pve_party_size_sum_{i_last}d')
            i_teamrate = i_group['team_rate'].mean().rename(f'team_rate_{i_last}d')
            i_team_n = i_group['team_n'].sum().rename(f'team_n_{i_last}d')

            d_new += [i_play, i_record, i_purchase, i_fatigue, i_login, i_hedonic, i_pvemax, i_pvemean, i_size,
                      i_teamrate, i_team_n] + i_topic
            d_new += [i_group[i_a].sum().rename(f'total_num_{i_a}_{i_last}d') for i_a in ACTIONS + raw_actions]

        d_yesterday = d_previous[d_previous[T] == (i_t - 1)]
        purchase = d_yesterday.groupby(CID)['Number of Purchases'].sum().rename(f'num_purchases_yesterday')
        d_new.append(purchase)
        d_new = pd.concat(d_new, 1)

        # current date
        d_current = d[d[T] == i_t]
        i_date = d_current[DATE].values[0]
        d_current.drop([T, DATE], 1, inplace=True)
        d_current.set_index(CID, inplace=True)

        # merge
        d2 = pd.concat([d_current, d_new], 1)
        # add character id without actions
        d2.reset_index(inplace=True)
        d2 = d2.merge(ids, 'outer')

        # fill na of party size features
        for i in ['pve_party_max', 'pve_party_mean', 'pve_party_size_sum']:
            d2[i] = d2[i].fillna(1)

        # fill na of other count features
        d2.fillna(0, inplace=True)
        d2[T] = i_t
        d2[DATE] = i_date

        assert d2.shape[0] == ids.__len__()  # each day, each characterid will have a record, even it is missing
        ds.append(d2)

    ds = pd.concat(ds, 0)

    new_keys = [i.replace(' ', '_') for i in ds.keys()]
    ds.set_axis(new_keys, 1, True)
    return ds


def process_id_map():
    d_id = pd.read_csv('other data/user_id.csv')
    d_id = d_id[~d_id.isna().any(1)]
    d_id.sort_values('createdate', inplace=True)
    d_id = d_id.groupby(PID).first()
    d_id.reset_index(inplace=True)
    d_id.to_csv('other data/user_id_pro.csv', index=False)


def replace_id(d):
    d_id = pd.read_csv('other data/user_id_pro.csv')
    d = d.merge(d_id, 'inner', left_on=ID, right_on=PID)

    # drop useless cols
    drops = [PID, 'createdate', ID, 'PVE 2']
    drops = [i for i in drops if i in d.keys()]
    d.drop(drops, 1, inplace=True)

    return d


def read_and_process_hedonic(path_hedonic='other data/hedonic.csv'):
    d_hedonic = pd.read_csv(path_hedonic, encoding='utf16')
    d_hedonic['Pop ID'] = d_hedonic.pop('popt_id')
    d_hedonic[DATE] = d_hedonic.pop('dayid')
    d_hedonic.pop('cashtimes_hed')
    d_hedonic.to_csv("process/other data/hedonic.csv", index=False)
    return d_hedonic


def read_and_extract_features(file='data/mean-left-hand-0-item-count.csv',
                              file_topics='process/factors/factor_data/mean-left-hand-0-item-count.csv',
                              output_path='process/features_with_topics/mean-left-hand-0-item-count.csv',
                              nrows=None):
    d = read_raw_data(file, nrows=nrows)

    # load hedonic data
    print("loading hedonic data and merging")
    d_hedonic = pd.read_csv("process/other data/hedonic.csv")
    d = d.merge(d_hedonic, 'left')
    d['cashamount_hed'].fillna(0, inplace=True)

    # replacing id
    d = replace_id(d)

    # topic
    d_t = pd.read_csv(file_topics, nrows=nrows)
    print(f'finished reading d2 with shape: {d_t.shape}')
    d_t = replace_id(d_t)
    d_t[DATE] = d_t[T]
    d_t.drop(T, 1, inplace=True)

    # id is inner
    id_valid = d_t[[CID]].drop_duplicates()
    d = d.merge(id_valid, 'inner')

    # other is left
    d = d.merge(d_t, 'left', left_on=[CID, DATE], right_on=[CID, DATE])

    d = feature_engineering(d)
    print(f"writing to {output_path}")
    d.to_csv(output_path, index=False)
    return d


#
# def merge_topics_files(file_feature='process/mean-left-hand-2-item-count.csv',
#                        file_topics='process/topics/mean-left-hand-2-item-count.csv',
#                        output_path='process/features_with_topics/mean-left-hand-2-item-count.csv',
#                        nrows=None):
#     d_f = pd.read_csv(file_feature, nrows=nrows)
#     print(f'finished reading d1 with shape: {d_f.shape}')
#
#
#
#
#     if 'p_LDA_topic1' in d_f.keys():
#         d_f['p_LDA_topic1'].fillna(0.5, inplace=True)
#     d_f.fillna(0, inplace=True)
#     del d_t
#     print(f'merged d with shape: {d_f.shape}, start writing to: {output_path}')
#     d_f.to_csv(output_path, index=False)


def calculate_fatigue_out():
    """
    Extract characterid by data that used out of fatigue during January 2011
    Output to "other data/fatigue_out.csv"
    No need to run if output file already exists.
    :return: None
    """
    file = os.path.join(os.environ.get("FATIGUE_DIR", "fatigue"), "data1.txt")
    d = pd.read_csv(file, encoding='utf-16')
    d['logdate'] = d['logdate'].astype(np.datetime64)
    d = d[d['logdate'].dt.month == 1]
    d['remain_fatigue'] = d['currentfatigue'] - d['changedfatigue']
    d = d[d['remain_fatigue'] <= 0]
    d[DATE] = d['logdate'].dt.date
    d = d[[CID, DATE]]
    d.drop_duplicates(inplace=True)

    d_id = pd.read_csv('other data/selected_users.csv')
    d = d_id.merge(d)
    d.to_csv('other data/fatigue_out.csv', index=False, encoding='utf-8')


def calculate_login_n():
    """
    calculate login_num by characterid and date during January 2011
    Output to "other data/login.csv"
    No need to run if output file already exists.
    :return: None
    """
    t0 = np.datetime64('2011-01-10')
    t_range = 22
    d_id = pd.read_csv('other data/selected_users.csv')
    d_login = pd.DataFrame()
    for i_t in range(t_range):
        i_date = t0 + i_t
        print(f'current date: {i_date}')
        i_d = pd.read_csv(os.path.join(os.environ.get("FATIGUE_DIR", "fatigue"), "pro", "d2", str(i_date)))
        i_d = i_d[i_d['actiontype'] == 'Login']
        i_d = d_id.merge(i_d)
        i_d = i_d.groupby([CID, DATE])[DATE].count().rename('login_num').reset_index()
        d_login = pd.concat([d_login, i_d], 0, ignore_index=True)
    d_login.to_csv('other data/login.csv', index=False, encoding='utf-8')


def calculate_action_n():
    """
    calculate login_num by characterid and date during January 2011
    Output to "other data/login.csv"
    No need to run if output file already exists.
    :return: None
    """
    t0 = np.datetime64('2011-01-10')
    t_range = 22
    d_id = pd.read_csv('other data/selected_users.csv')
    d_n = pd.DataFrame()
    for i_t in range(t_range):
        i_date = t0 + i_t
        print(f'current date: {i_date}')
        i_d = pd.read_csv(os.path.join(os.environ.get("FATIGUE_DIR", "fatigue"), "pro", "d2", str(i_date)))
        i_d = d_id.merge(i_d)
        i_d = i_d.groupby([CID, DATE, 'actiontype'])[DATE].count().rename('action_num').reset_index()
        d_n = pd.concat([d_n, i_d], 0, ignore_index=True)
    d_n.to_csv('other data/action_n.csv', index=False, encoding='utf-8')


def convert_action_n():
    d = pd.read_csv('other data/action_n.csv')
    d = pd.pivot_table(d, 'action_num', [CID, DATE], 'actiontype')
    d.fillna(0, inplace=True)
    d.reset_index(inplace=True)
    d.to_csv('other data/action_table.csv', index=False)


def char_features(file='other data/user_char.txt', file_friend = 'other data/friendmake_his_1012.txt'):
    """calculate tenure of characteristics"""

    # read data
    d = pd.read_csv(file, encoding=None, usecols=['characterid', 'jobcode', 'createdate'])

    # calculate tenure
    d['createdate'] = d['createdate'].astype(np.datetime64)
    t = d['createdate'].max() - d['createdate']
    d['tenure'] = t.dt.days

    # calculate gender
    male_job = [1, 11, 12, 23, 24, 25, 26, 4, 20, 22, 41, 42, 43, 44]
    d['male'] = d['jobcode'].apply(lambda x: x in male_job).astype(np.uint8)

    # friend n
    d_f = pd.read_csv(file_friend)
    f_n = d_f.groupby(CID)['friendcharacterid'].count()
    f_n = f_n.rename('friendmake_n').reset_index()

    # merge and output
    d = d.merge(f_n, 'left')
    d['friendmake_n'].fillna(0, inplace=True)
    d.drop(['createdate', 'jobcode'], 1, inplace=True)
    d.to_csv('process/other data/user_char.csv', index=False)


def process_pve_data(file='other data/pve_daily.txt'):
    # read pve daily data
    d = pd.read_csv(file)
    # the key of date
    d[DATE] = d['startday']
    # group by characterid and date
    d['team'] = (d['partysize'] > 1) + 0
    g = d.groupby([CID, DATE])['partysize']
    g2 = d.groupby([CID, DATE])['team']
    # statistics of pve party size
    y = [g.max().rename('pve_party_max'), g.mean().rename('pve_party_mean'), g.sum().rename('pve_party_size_sum'),
         g2.mean().rename('team_rate'), g2.sum().rename('team_n')]
    y = pd.concat(y, 1)
    y.reset_index(inplace=True)
    y.to_csv('process/other data/pve_party_size.csv', index=False)


#
# def factor_extract(file='data/mean-left-hand-0-item-count.csv'):
#     d = pd.read_csv(file, nrows=10000)
#     X = ['PVE 1', 'SkillChange', 'FriendMake', 'Trade', 'PVP', 'GuildJoin']
#     transformer = FactorAnalysis(5, random_state=0)
#     transformer.fit(d[X])
#     transformer.components_
#     x2 = transformer.transform(d[X])

if __name__ == '__main__':
    read_and_extract_features()
