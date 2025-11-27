import pandas as pd


class Data_loader():
    def __init__(self, dataset, version):
        self.dataset = dataset
        self.version = version
        if dataset == 'ml-1m':
            self.sep = '::'
            self.names = ['userId', 'movieId', 'rating', 'timestamp']
            self.path_for_whole = './ml-1m/ratings.dat'
            self.path_for_train = './ml-1m/train_1m%s.dat' % (version)
            self.path_for_test = './ml-1m/test_1m%s.dat' % (version)
            self.num_u = 6040
            self.num_v = 3952
        elif dataset == 'amazon':
            self.sep = ','
            self.names = ['userId', 'movieId', 'rating']
            self.path_for_whole = './amazon-book/amazon-book_rating.csv'
            self.path_for_train = './amazon-book/train_amazon%s.dat' % (version)
            self.path_for_test = './amazon-book/test_amazon%s.dat' % (version)
            self.num_u = 13353
            self.num_v = 115397
        elif dataset == 'yelp':
            self.sep = ','
            self.names = ['userId', 'movieId', 'rating']
            self.path_for_whole = './yelp/yelp_rating.csv'
            self.path_for_train = './yelp/train_yelp%s.dat' % (version)
            self.path_for_test = './yelp/test_yelp%s.dat' % (version)
            self.num_u = 41772
            self.num_v = 30037
        elif dataset == 'douban':
            self.sep = ','
            self.names = ['userId', 'movieId', 'rating']
            self.path_for_whole = './douban/douban_ratings.csv'
            self.path_for_train = './douban/train_douban%s.dat' % (version)
            self.path_for_test = './douban/test_douban%s.dat' % (version)
            self.num_u = 41772
            self.num_v = 30037
        elif dataset == 'jester':
            self.sep = ','
            self.names = ['userId', 'movieId', 'rating']
            self.path_for_whole = './jester/jester_rating.csv'
            self.path_for_train = './jester/train_jester%s.dat' % (version)
            self.path_for_test = './jester/test_jester%s.dat' % (version)
            self.num_u = 41772
            self.num_v = 30037
        else:
            raise NotImplementedError(
                "Incorrect dataset, you can choose the dataset in ('ml-1m', 'amazon', 'yelp', 'douban')")

    def data_load(self):
        # 读取数据
        if self.dataset == 'ml-1m':
            self.whole_ = pd.read_csv(self.path_for_whole, names=self.names, sep=self.sep,
                                    engine='python', usecols=['userId', 'movieId', 'rating'])
            self.train_set = pd.read_csv(self.path_for_train, engine='python', names=self.names,
                                       usecols=['userId', 'movieId', 'rating'])
            self.test_set = pd.read_csv(self.path_for_test, engine='python', names=self.names,
                                      usecols=['userId', 'movieId', 'rating'])
        else:  # For amazon, yelp and douban
            self.whole_ = pd.read_csv(self.path_for_whole, sep=self.sep,
                                    names=['userId', 'movieId', 'rating'],
                                    skiprows=1, usecols=['userId', 'movieId', 'rating'])
            self.train_set = pd.read_csv(self.path_for_train, sep=self.sep,
                                       names=['userId', 'movieId', 'rating'],
                                       skiprows=1, usecols=['userId', 'movieId', 'rating'])
            self.test_set = pd.read_csv(self.path_for_test, sep=self.sep,
                                      names=['userId', 'movieId', 'rating'],
                                      skiprows=1, usecols=['userId', 'movieId', 'rating'])
            self.test_set = pd.read_csv(self.path_for_test, sep=self.sep,
                                      names=['userId', 'movieId', 'rating'],
                                      skiprows=1, usecols=['userId', 'movieId', 'rating'])

        # 确保rating是数值类型
        self.train_set['rating'] = pd.to_numeric(self.train_set['rating'])
        self.test_set['rating'] = pd.to_numeric(self.test_set['rating'])

        # 确保ID在有效范围内
        self.train_set['userId'] = self.train_set['userId'].clip(1, self.num_u)
        self.train_set['movieId'] = self.train_set['movieId'].clip(1, self.num_v)
        self.test_set['userId'] = self.test_set['userId'].clip(1, self.num_u)
        self.test_set['movieId'] = self.test_set['movieId'].clip(1, self.num_v)

        # 验证ID范围
        assert self.train_set['userId'].max() <= self.num_u, f"User ID exceeds maximum: {self.train_set['userId'].max()} > {self.num_u}"
        assert self.train_set['movieId'].max() <= self.num_v, f"Item ID exceeds maximum: {self.train_set['movieId'].max()} > {self.num_v}"
        assert self.test_set['userId'].max() <= self.num_u, f"Test user ID exceeds maximum: {self.test_set['userId'].max()} > {self.num_u}"
        assert self.test_set['movieId'].max() <= self.num_v, f"Test item ID exceeds maximum: {self.test_set['movieId'].max()} > {self.num_v}"




        return self.train_set, self.test_set