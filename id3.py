import sys
import math
from collections import Counter, defaultdict


class Node:

    def __init__(self, feature=None, prediction=None, majority=None):

        self.feature = feature
        self.prediction = prediction
        self.majority = majority
        self.subtrees = {}


class ID3:

    def __init__(self, max_depth=None):

        self.max_depth = max_depth
        self.tree = None
        self.header = None

    def fit(self, data, header):

        self.header = header
        features = []
        for i in range(len(header) - 1):
            features.append(i)
        self.tree = self.id3(data, data, features, 0)

    def predict(self, test_data):

        all_predictions = []
        for row in test_data:
            one_prediction = self.predict_row(row, self.tree)
            all_predictions.append(one_prediction)
        return all_predictions

    def predict_row(self, row, node):

        if node.prediction is not None:
            return node.prediction

        value = row[node.feature]

        if value not in node.subtrees:
            return node.majority

        return self.predict_row(row, node.subtrees[value])

    def id3(self, D, D_parent, X, depth):

        if len(D) == 0:
            return Node(prediction=most_common_class(D_parent))  #Najčešća oznaka primjera u nadčvoru

        v = most_common_class(D)                                 #Najčešća oznaka primjera u čvoru  

        if len(X) == 0 or all_same_class(D):
            return Node(prediction=v)
        
        x = choose_best_feature(D, X, self.header)           #Najdiskriminativnija značajka
        
        node = Node(feature=x, majority=v)         

        if self.max_depth is not None and depth >= self.max_depth:
            return Node(prediction=v)

        all_values = []                                   #Subtrees = {}
        for row in D:
            all_values.append(row[x])
        values = set(all_values)                            

        for v in values:                                #v in V(x)

            subset = []
            for row in D:                               #D_{x=v}
                if row[x] == v:
                    subset.append(row)                  
            remaining = []                              #X \ {x}
            for f in X:
                if f != x:
                    remaining.append(f)      

            node.subtrees[v] = self.id3(subset,D,remaining,depth + 1) #t <- id3(D_{x=v}, D, X \ {x}) && subtrees <- subtrees U {v, t}

        return node

    def print_branches(self):

        print("[BRANCHES]:")
        self.print_branch_recursive(self.tree, 1, [])

    def print_branch_recursive(self, node, depth, path):

        if node.prediction is not None:

            print(" ".join(path), node.prediction)
            return

        feature_name = self.header[node.feature]

        for value in sorted(node.subtrees.keys()):

            new_path = path + [f"{depth}:{feature_name}={value}"]

            self.print_branch_recursive(
                node.subtrees[value],
                depth + 1,
                new_path
            )


def entropy(data):

    c = []
    for row in data:
        c.append(row[-1])
    counts = Counter(c)
    
    total = len(data)

    ent = 0

    for count in counts.values():

        p = count / total

        if p > 0:
            ent -= p * math.log2(p)

    return ent


def information_gain(data, index):

    entropyS = entropy(data)
    featureSets = defaultdict(list)

    for row in data:
        featureSets[row[index]].append(row)

    entropyFeature = 0
    total = len(data)

    for subset in featureSets.values():

        weight = len(subset) / total
        entropyFeature += weight * entropy(subset)

    return entropyS - entropyFeature


def all_same_class(data):

    first = data[0][-1]

    for row in data:

        if row[-1] != first:
            return False

    return True


def most_common_class(data):

    counts = Counter(row[-1] for row in data)
    maxCount = max(counts.values())

    candidates = []

    for label, count in counts.items():

        if count == maxCount:
            candidates.append(label)

    return sorted(candidates)[0]


def choose_best_feature(data, features, header):

    bestGain = -1
    bestIndex = -1

    for i in features:

        gain = information_gain(data, i)

        if gain > bestGain:

            bestGain = gain
            bestIndex = i

        elif gain == bestGain and header[i] < header[bestIndex]:
            bestIndex = i

    return bestIndex


def accuracy(predictions, actual):
    correct = 0
    total = len(predictions) 

    
    for i in range(total):
        p = predictions[i]  
        a = actual[i]       

        if p == a:
            correct += 1

    return correct / total


def confusion_matrix(predictions, actual):

    labels = sorted(set(actual))

    matrix = {}
    for real in labels:
        matrix[real] = {}
        for predicted in labels:
            matrix[real][predicted] = 0

    total = len(predictions)
    for i in range(total):
        p = predictions[i]  
        a = actual[i]
        matrix[a][p] += 1

    print("[CONFUSION_MATRIX]:")

    for real in labels:
        row = []
        for predicted in labels:
            n = matrix[real][predicted]
            row.append(str(n))
        print(" ".join(row))


def read_file(filename):
    f = open(filename, "r", encoding="utf-8")

    lines = []
    for line in f:
        clean_line = line.strip()
        if clean_line and not clean_line.startswith("#"):
            lines.append(clean_line)
    f.close()

    table = []
    for line in lines:
        table.append(line.split(","))

    header = table[0]
    data = table[1:]
    return header, data


def main():

    train_header, train_data = read_file(sys.argv[1])
    test_header, test_data = read_file(sys.argv[2])

    if len(sys.argv) == 4:
        model = ID3(int(sys.argv[3]))
    else:
        model = ID3()

    model.fit(train_data, train_header)

    model.print_branches()

    predictions = model.predict(test_data)

    print("[PREDICTIONS]:", " ".join(predictions))

    actual = [row[-1] for row in test_data]

    acc = accuracy(predictions, actual)

    print("[ACCURACY]:", format(acc, ".5f"))

    confusion_matrix(predictions, actual)


if __name__ == "__main__":
    main()
