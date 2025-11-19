import numpy as np
from collections import Counter
from models.base_model import BaseModel

class Node:
    def __init__(self, attribute=None, label=None, is_leaf=False):
        self.attribute = attribute
        self.label = label
        self.is_leaf = is_leaf
        self.children = {} # dict {value: Node} for categorical
        self.split_value = None # threshold for continuous
        self.is_continuous = False
        self.default_child = None
        self.most_common_path = None

class DecisionTreeC45(BaseModel):
    def __init__(self, min_samples_split=2, max_depth=100, pruning=False, gain_ratio_heuristic=False):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.pruning = pruning
        self.gain_ratio_heuristic = gain_ratio_heuristic
        
        self.root_ = None
        self.feature_types_ = []
        self._X = None
        self._y = None

    def fit(self, X, y):
        X_all = np.array(X)
        y_all = np.array(y)
        
        self.feature_types_ = self._detect_feature_types(X_all)
        
        if self.pruning:
            indices = np.arange(len(y_all))
            train_indices = []
            val_indices = []
            
            classes, y_indices = np.unique(y_all, return_inverse=True)
            
            np.random.seed(42) # NOTE: idk is it better to leave it like this for reproducible or not
            
            for k in range(len(classes)):
                cls_idxs = indices[y_indices == k]
                np.random.shuffle(cls_idxs)
                
                n_class = len(cls_idxs)
                n_train = int(0.8 * n_class)
                

                train_indices.extend(cls_idxs[:n_train])
                val_indices.extend(cls_idxs[n_train:])
            
            train_idx = np.array(train_indices)
            val_idx = np.array(val_indices)
            
            np.random.shuffle(train_idx)
            np.random.shuffle(val_idx)
            
            self._X = X_all[train_idx]
            self._y = y_all[train_idx]
            X_val = X_all[val_idx]
            y_val = y_all[val_idx]
            
            attributes = list(range(self._X.shape[1]))
            examples = np.arange(len(self._y)) 
            
            # create tree
            self.root_ = self._decision_tree_learning(examples, attributes, parent_examples=None)
            
            # prune
            print(f"Pruning tree using {len(y_val)} validation samples...")
            self._prune(self.root_, X_val, y_val)
            
        else:
            # standard fit
            self._X = X_all
            self._y = y_all
            attributes = list(range(self._X.shape[1]))
            examples = np.arange(len(self._y))
            self.root_ = self._decision_tree_learning(examples, attributes, parent_examples=None)

    def predict(self, X):
        X = np.array(X)
        predictions = [self._predict_single(x, self.root_) for x in X]
        return np.array(predictions)


    def _decision_tree_learning(self, examples, attributes, parent_examples, depth=0):
        # empty
        if len(examples) == 0:
            return Node(label=self._plurality_value(parent_examples), is_leaf=True)
        
        # entropy = 0
        unique_classes = np.unique(self._y[examples])
        if len(unique_classes) == 1:
            return Node(label=unique_classes[0], is_leaf=True)
        
        # no attribute left
        if not attributes or depth >= self.max_depth or len(examples) < self.min_samples_split:
            return Node(label=self._plurality_value(examples), is_leaf=True)
        
        best_attr, best_split_val, is_continuous = self._choose_best_attribute(examples, attributes)
        
        if best_attr is None:
             return Node(label=self._plurality_value(examples), is_leaf=True)

        tree = Node(attribute=best_attr)
        tree.is_continuous = is_continuous
        tree.split_value = best_split_val
        tree.label = self._plurality_value(examples)

        # split n recursion
        if is_continuous:
            exs_left = examples[self._X[examples, best_attr].astype(float) <= best_split_val]
            exs_right = examples[self._X[examples, best_attr].astype(float) > best_split_val]
            
            if len(exs_left) >= len(exs_right):
                tree.most_common_path = '<='
            else:
                tree.most_common_path = '>'
            
            subtree_left = self._decision_tree_learning(exs_left, attributes, examples, depth + 1)
            tree.children['<='] = subtree_left
            
            subtree_right = self._decision_tree_learning(exs_right, attributes, examples, depth + 1)
            tree.children['>'] = subtree_right
            
        else:
            unique_vals = np.unique(self._X[examples, best_attr])
            new_attributes = [a for a in attributes if a != best_attr]
            
            for v_k in unique_vals:
                exs = examples[self._X[examples, best_attr] == v_k]
                subtree = self._decision_tree_learning(exs, new_attributes, examples, depth + 1)
                tree.children[v_k] = subtree
            
            if len(unique_vals) > 0:
                largest_branch_val = max(unique_vals, key=lambda v: len(examples[self._X[examples, best_attr] == v]))
                tree.default_child = tree.children[largest_branch_val]

        return tree


    def _prune(self, node, X_val, y_val):
        if node.is_leaf or len(X_val) == 0:
            return

        # filter validation data for children
        if node.is_continuous:
            try:
                val_col = X_val[:, node.attribute].astype(float)
                mask_known = ~np.isnan(val_col)
                
                # only route known values for pruning validation
                # (simplification: ignore missing values during pruning eval to avoid noise)
                if np.any(mask_known):
                    mask_left = (val_col <= node.split_value) & mask_known
                    mask_right = (val_col > node.split_value) & mask_known
                    
                    if '<=' in node.children:
                        self._prune(node.children['<='], X_val[mask_left], y_val[mask_left])
                    if '>' in node.children:
                        self._prune(node.children['>'], X_val[mask_right], y_val[mask_right])
            except:
                pass
        else:
            val_col = X_val[:, node.attribute]
            for val, child in node.children.items():
                mask = (val_col == val)
                if np.any(mask):
                    self._prune(child, X_val[mask], y_val[mask])

        y_pred_tree = [self._predict_single(x, node) for x in X_val]
        acc_tree = np.mean(np.array(y_pred_tree) == y_val)
        
        acc_leaf = np.mean(y_val == node.label)
        
        if acc_leaf >= acc_tree:
            node.is_leaf = True
            node.children = {}

    def _plurality_value(self, examples):
        if examples is None or len(examples) == 0: return None
        labels = self._y[examples]
        return Counter(labels).most_common(1)[0][0]

    def _choose_best_attribute(self, examples, attributes):
        best_gain_ratio = -1
        best_attr = None
        best_split_val = None
        best_is_continuous = False
        
        s_entropy = self._calculate_entropy(self._y[examples])
        
        candidates = [] 
        gains = []
        
        for attr in attributes:
            if self.feature_types_[attr] == 'continuous':
                split_val, gain = self._find_best_continuous_split(examples, attr, s_entropy)
                candidates.append((attr, split_val, True, gain))
                gains.append(gain)
            else:
                gain = self._calculate_gain(examples, attr, s_entropy)
                candidates.append((attr, None, False, gain))
                gains.append(gain)

        avg_gain = np.mean(gains) if gains else 0

        for attr, split_val, is_cont, gain in candidates:
            if self.gain_ratio_heuristic and gain < avg_gain and avg_gain > 1e-5:
                continue
                
            split_info = self._calculate_split_info(examples, attr, split_val, is_cont)
            ratio = gain / split_info if split_info > 1e-9 else 0
            
            if ratio > best_gain_ratio:
                best_gain_ratio = ratio
                best_attr = attr
                best_split_val = split_val
                best_is_continuous = is_cont

        return best_attr, best_split_val, best_is_continuous

    def _find_best_continuous_split(self, examples, attr, s_entropy):
        X_col = self._X[examples, attr].astype(float)
        y_col = self._y[examples]
        
        mask = ~np.isnan(X_col)
        X_col = X_col[mask]
        y_col = y_col[mask]
        
        if len(X_col) < 2: return None, 0
        
        sorted_indices = np.argsort(X_col)
        X_sorted = X_col[sorted_indices]
        y_sorted = y_col[sorted_indices]
        
        changes = np.where(y_sorted[:-1] != y_sorted[1:])[0]
        if len(changes) == 0: return None, 0
        
        candidates = (X_sorted[changes] + X_sorted[changes + 1]) / 2
        
        best_gain = -1
        best_split = None
        n = len(y_col)
        
        for threshold in candidates:
            mask_left = X_col <= threshold
            y_left = y_col[mask_left]
            y_right = y_col[~mask_left]
            
            remainder = (len(y_left)/n * self._calculate_entropy(y_left)) + \
                        (len(y_right)/n * self._calculate_entropy(y_right))
            
            gain = s_entropy - remainder
            if gain > best_gain:
                best_gain = gain
                best_split = threshold
                
        fraction_known = len(X_col) / len(examples)
        return best_split, best_gain * fraction_known

    def _calculate_gain(self, examples, attr, s_entropy):
        X_col = self._X[examples, attr]
        y_col = self._y[examples]
        
        mask_known = (X_col != 'nan') & (X_col != None)
        y_known = y_col[mask_known]
        X_known = X_col[mask_known]
        
        if len(y_known) == 0: return 0

        n = len(y_known)
        values, counts = np.unique(X_known, return_counts=True)
        
        remainder = 0
        for val, count in zip(values, counts):
            subset_y = y_known[X_known == val]
            remainder += (count / n) * self._calculate_entropy(subset_y)
            
        gain = s_entropy - remainder
        fraction_known = len(y_known) / len(examples)
        return gain * fraction_known

    def _calculate_split_info(self, examples, attr, split_val, is_continuous):
        X_col = self._X[examples, attr]
        n = len(examples)
        
        if is_continuous:
            X_col = X_col.astype(float)
            mask = ~np.isnan(X_col)
            X_clean = X_col[mask]
            if len(X_clean) == 0: return 1
            
            count_left = np.sum(X_clean <= split_val)
            count_right = np.sum(X_clean > split_val)
            counts = [count_left, count_right]
        else:
            _, counts = np.unique(X_col, return_counts=True)
            
        split_info = 0
        for count in counts:
            if count > 0:
                p = count / n
                split_info -= p * np.log2(p)
        return split_info

    def _calculate_entropy(self, y):
        if len(y) == 0: return 0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return -np.sum(probs * np.log2(probs))

    def _detect_feature_types(self, X):
        types = []
        for i in range(X.shape[1]):
            if np.issubdtype(X[:, i].dtype, np.number):
                types.append('continuous')
            else:
                types.append('categorical')
        return types

    def _predict_single(self, x, node):
        if node.is_leaf:
            return node.label
            
        feature_val = x[node.attribute]
        
        if node.is_continuous:
            try:
                val = float(feature_val)
                
                # MISSING VALUE HANDLING (pake strategy 1: Most Common Path)
                if np.isnan(val):
                    if node.most_common_path == '<=':
                        return self._predict_single(x, node.children['<='])
                    elif node.most_common_path == '>':
                        return self._predict_single(x, node.children['>'])
                    else:
                        return node.label
                
                if val <= node.split_value:
                    if '<=' in node.children:
                        return self._predict_single(x, node.children['<='])
                else:
                    if '>' in node.children:
                        return self._predict_single(x, node.children['>'])
            except ValueError:
                pass
        else:
            if feature_val in node.children:
                return self._predict_single(x, node.children[feature_val])
            elif node.default_child:
                return self._predict_single(x, node.default_child)
                
        return node.label