import numpy as np

class DecisionTree:
    """
    Decision tree class.

    Attributes
    ----------
    max_depth : int
        Max amount of recursive calls.
    min_samples_split : int
        Minimum samples needed to be considered for splitting.
    min_samples_leaf : int
        Minimum samples needed to become a leaf node.
    root : dict[str, any]
            Stores entire decision tree. Each node is a dict with keys.
                feature_index : int
                    Index of feature used for split.
                threshold : float | int
                    Threshold value used for split.
                left_tree : dict | float
                    Left subtree of current node. If not leaf node, a dict with same keys as root.
                    If it's a leaf it returns a float representing mean target value.
                right_tree : dict | float
                    Right subtree of current node. If not leaf node, a dict with same keys as root.
                    If it's a leaf it returns a float representing mean target value.
                is_categorical : bool
                    Flag that determines if variable is categorical.

    Methods 
    -------
    fit(X, y)
        Builds and stores the tree.
    loss_MSE(y_pred, y_true)
        Calculates loss.
    split(X, y, feature_index. threshold)
        Splits the data into left and right based on a threshold.
    best_split(X,y)
        Determines which feature_index and threshold is best for splitting.
    build_tree(X, y, depth)
        Builds the left and right tree and returns leaf nodes.
    predict(X)
        Predicts target variable given input features.
    _traverse(row, node)
        Predict helper function to navigate tree structure through stored dict values.
    """

    def __init__(self, max_depth: int = 1, min_samples_split: int = 1, min_samples_leaf: int = 1) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Builds and stores the tree.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape(n_samples,).

        Sets
        ----
        root : dict[str, any]
            Stores entire decision tree. Each node is a dict with keys.
                feature_index : int
                    Index of feature used for split.
                threshold : float | int
                    Threshold value used for split.
                left_tree : dict | float
                    Left subtree of current node. If not leaf node, a dict with same keys as root.
                    If it's a leaf it returns a float representing mean target value.
                right_tree : dict | float
                    Right subtree of current node. If not leaf node, a dict with same keys as root.
                    If it's a leaf it returns a float representing mean target value.
                is_categorical : bool
                    Flag that determines if variable is categorical.
        """
        self.root = self.build_tree(X, y)

    def loss_MSE(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        calculates total loss for all sample.

        y_pred : numpy.ndarray
            Predicted target values. Shape (n_samples,).
        y_true : numpy.ndarray
            True target values. Shape (n_samples,).
        
        Returns
        -------
        loss : float
            Mean squared difference between predicted and true target values.
        """
        return np.mean(((y_pred - y_true)**2))
    
    def split(self, X: np.ndarray, y: np.ndarray, feature_index: int, threshold: float | int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Splits the data into left and right based on threshold value.

        X : numpy.ndarray
            Inpute features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape (n_samples,).
        feature_index : int
            Index of feature being considered for split.
        threshold : float | int
            Threshold value being considered for split.
        
        Returns
        -------
        X_left : numpy.ndarray
            Input features for the left split. Shape (n_samples, n_features).
        y_left : numpy.ndarray
            True target features for the left split. Shape (n_samples,).
        X_right : numpy.ndarray
            Input features for the right split. Shape (n_samples, n_features).
        y_right : numpy.ndarray
            True target features for the right split. Shape (n_samples,).
        """
        
        # check categorical
        if len(np.unique(X[:,feature_index])) <= 10:
            mask = X[:,feature_index] == threshold
        
        # numeric
        else:
            mask = X[:,feature_index] <= threshold

        X_left = X[mask]
        y_left = y[mask]

        X_right = X[~mask]
        y_right = y[~mask]

        split = (X_left, y_left, X_right, y_right)

        return split
    
    def best_split(self, X: np.ndarray, y: np.ndarray) -> tuple[int, float | int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """
        Calculates best split.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape (n_samples,).

        Returns
        -------
        feature_index : int
            Index of feature to split at.
        threshold : float | int
            threshold value of best split.
        X_left : numpy.ndarray
            Input features for left tree. Shape (n_samples, n_features).
        y_left : numpy.ndarray
            True target values for left tree. Shape (n_samples,).
        X_right : DataFrame
            Input features for right tree. Shape (n_samples, n_features).
        y_right : numpy.ndarray
            True target values for right tree. Shape (n_samples,).
        is_categorical : bool
            Flag that determines if feature was categorical.
        """
        
        # initialize loss and best split
        best_loss = float("inf")
        best_split = None

        for feature_index in range(X.shape[1]):

            # check categorical 
            if len(np.unique(X[:,feature_index])) <= 10:

                for threshold in np.unique(X[:,feature_index]):
                    X_left, y_left, X_right, y_right = self.split(X, y, feature_index, threshold)

                    if len(X_left) <= self.min_samples_leaf or len(X_right) <= self.min_samples_leaf:
                        continue

                    weighted_loss = ((len(X_left) / (len(X_left) + len(X_right))) * self.loss_MSE(y_left, np.mean(y_left)) + 
                                    (len(X_right) / (len(X_left) + len(X_right))) * self.loss_MSE(y_right, np.mean(y_right)))
                    
                    if weighted_loss <= best_loss:
                        is_categorical = True
                        best_split = (feature_index, threshold, X_left, y_left, X_right, y_right, is_categorical)
                        best_loss = weighted_loss
            
            else:
                values = np.sort(np.unique(X[:,feature_index]))
                thresholds = (values[:-1] + values[1:]) / 2

                for threshold in thresholds:
                    X_left, y_left, X_right, y_right = self.split(X, y, feature_index, threshold)

                    if len(X_left) <= self.min_samples_leaf or len(X_right) <= self.min_samples_leaf:
                        continue

                    weighted_loss = ((len(X_left) / (len(X_left) + len(X_right))) * self.loss_MSE(y_left, np.mean(y_left)) + 
                                    (len(X_right) / (len(X_left) + len(X_right))) * self.loss_MSE(y_right, np.mean(y_right)))
                    
                    if weighted_loss <= best_loss:
                        is_categorical = False
                        best_split = (feature_index, threshold, X_left, y_left, X_right, y_right, is_categorical)
                        best_loss = weighted_loss
                
        if best_split is None:
            return None
        
        return best_split

    def build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> float | dict[str, any]:
        """
        If leaf returns mean of target values. Else if not leaf creates left and right branches.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape (n_samples,).
        depth : int
            Current depth of tree.

        Returns
        -------
        If node is leaf returns mean of target values. If node is not leaf
        returns dict:
            feature_index : int
                        Index of feature used for split.
                    threshold : float | int
                        Threshold value used for split.
                    left_tree : dict | float
                        Left subtree of current node. If not leaf node, a dict with same keys as root.
                        If it's a leaf it returns a float representing mean target value.
                    right_tree : dict | float
                        Right subtree of current node. If not leaf node, a dict with same keys as root.
                        If it's a leaf it returns a float representing mean target value.
                    is_categorical : bool
                        Flag that determines if variable is categorical.
        """
        
        if depth >= self.max_depth:
            return np.mean(y)
        
        if len(y) < self.min_samples_split:
            return np.mean(y)
        
        split = self.best_split(X, y)

        if split is None:
            return np.mean(y)
        
        feature_index, threshold, X_left, y_left, X_right, y_right, is_categorical = split

        left_tree = self.build_tree(X_left, y_left, depth = depth + 1)
        right_tree = self.build_tree(X_right, y_right, depth = depth + 1)

        return {
                "feature_index" : feature_index,
                "threshold" : threshold,
                "left_tree" : left_tree,
                "right_tree" : right_tree,
                "is_categorical" : is_categorical
               }
    
    def predict(self, X: np.ndarray) -> list:
        """
        Predicts target values given input features.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).

        Returns
        -------
        predictions : list
            List of predicted value for each sample.
        """
        predictions = []

        for row in X:
            predictions.append(self._traverse(row, self.root))

        return predictions
    
    def _traverse(self, row: np.ndarray, node: float | dict) -> float | dict[str, any]:
        """
        Predict helper function used to navigate stored nodes.

        Parameters
        ----------
        row : numpy.ndarray
            Sample. Shape (1, n_features).
        node : float | dict.
            Float if leaf else dict:
                feature_index : int
                        Index of feature used for split.
                    threshold : float | int
                        Threshold value used for split.
                    left_tree : dict | float
                        Left subtree of current node. If not leaf node, a dict with same keys as root.
                        If it's a leaf it returns a float representing mean target value.
                    right_tree : dict | float
                        Right subtree of current node. If not leaf node, a dict with same keys as root.
                        If it's a leaf it returns a float representing mean target value.
                    is_categorical : bool
                        Flag that determines if variable is categorical.
        
        Returns
        -------
        node : float | dict
            Float if leaf else dict:
                feature_index : int
                        Index of feature used for split.
                    threshold : float | int
                        Threshold value used for split.
                    left_tree : dict | float
                        Left subtree of current node. If not leaf node, a dict with same keys as root.
                        If it's a leaf it returns a float representing mean target value.
                    right_tree : dict | float
                        Right subtree of current node. If not leaf node, a dict with same keys as root.
                        If it's a leaf it returns a float representing mean target value.
                    is_categorical : bool
                        Flag that determines if variable is categorical.
        """

        if not isinstance(node, dict):
            return node

        if node["is_categorical"]:
            if row[node["feature_index"]] == node["threshold"]:
                return self._traverse(row, node["left_tree"])
            
            else:
                return self._traverse(row, node["right_tree"])
            
        else:
            if row[node["feature_index"]] <= node["threshold"]:
                return self._traverse(row, node["left_tree"])
            
            else:
                return self._traverse(row, node["right_tree"])

class RandomForest:
    """
    Random forest class.

    Attributes
    ----------
    trees : list
        List of stored trees.
    n_estimators : int
        Number of DecisionTrees in ensemble.
    max_depth : int
        Max depth of each tree.
    min_samples : int
        Minimum samples needed to be considered for splitting for all trees.
    min_samples_leaf : int
        Minimum samples needed to form a leaf node for all trees.
    
    Methods
    -------
    fit(X, y)
        Fits random forest to input data.
    bootstrapping(X, y)
        Shuffles inpute data with replacement.
    predict(X)
        Gets prediction from each tree and averages outputs.
    """

    def __init__(self, n_estimators: int, max_depth: int, min_samples_split: int, min_samples_leaf: int) -> None:
        self.trees = []
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fits random forest to input data.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape (n_samples,)
        
        Sets
        ----
        trees : list
            Appends trained tree to list of trees.
        """
        for _ in range(self.n_estimators):
            tree = DecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split, min_samples_leaf=self.min_samples_leaf)
            X_boot, y_boot = self.bootstrapping(X, y)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def bootstrapping(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Shuffles data with replacement.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        y : numpy.ndarray
            True target values. Shape (n_samples,).

        Returns
        -------
        X_boot : numpy.ndarray
            Shuffled input data. Shape (n_samples, n_features).
        y_boot : numpy.ndarray
            Shuffled true target values. Shape (n_samples,).
        """
        indices = np.random.choice(X.shape[0], size = X.shape[0], replace = True)
        X_boot = X[indices]
        y_boot = y[indices]
        
        return X_boot, y_boot
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Averages results from each tree for their respective samples.

        Parameters
        ----------
        X : numpy.ndarray
            Input features. Shape (n_samples, n_features).
        
        Returns
        -------
        final_predictions : np.ndarray
            Predicted value for each sample. Shape (n_samples, 1).
        """
        all_predictions = np.array([tree.predict(X) for tree in self.trees])
        final_predictions = np.mean(all_predictions, axis = 0)

        return final_predictions