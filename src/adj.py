#!/usr/bin/env python
"""Spatial graph construction."""

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
from scipy import stats
from scipy.spatial import distance
from torch_sparse import SparseTensor


class graph:
    """Build the spatial graph."""

    def __init__(
        self,
        data,
        k,
        rad_cutoff=150,
        distType="BallTree",
    ):
        super(graph, self).__init__()
        self.data = data
        self.distType = distType
        self.k = k
        self.rad_cutoff = rad_cutoff

    def graph_computing(self):
        """Build the edge list."""

        dist_list = [
            "euclidean",
            "braycurtis",
            "canberra",
            "mahalanobis",
            "chebyshev",
            "cosine",
            "jensenshannon",
            "mahalanobis",
            "minkowski",
            "seuclidean",
            "sqeuclidean",
            "hamming",
            "jaccard",
            "jensenshannon",
            "kulsinski",
            "mahalanobis",
            "matching",
            "minkowski",
            "rogerstanimoto",
            "russellrao",
            "seuclidean",
            "sokalmichener",
            "sokalsneath",
            "sqeuclidean",
            "wminkowski",
            "yule",
        ]

        if self.distType == "spearmanr":
            spear_corr, _ = stats.spearmanr(self.data, axis=1)
            graphList = []
            for node_idx in range(self.data.shape[0]):
                tmp = spear_corr[node_idx, :].reshape(1, -1)
                res = tmp.argsort()[0][-(self.k + 1) :]
                for neighbor_idx in np.arange(0, self.k):
                    graphList.append((node_idx, res[neighbor_idx]))
            print("%.4f neighbors per cell on average." % (len(graphList) / self.data.shape[0]))

        elif self.distType == "BallTree":
            from sklearn.neighbors import BallTree

            tree = BallTree(self.data)
            _, ind = tree.query(self.data, k=self.k + 1)
            indices = ind[:, 1:]
            graphList = []
            for node_idx in range(self.data.shape[0]):
                for neighbor_idx in np.arange(0, indices.shape[1]):
                    graphList.append((node_idx, indices[node_idx][neighbor_idx]))
            print("%.4f neighbors per cell on average." % (len(graphList) / self.data.shape[0]))

        elif self.distType == "KDTree":
            from sklearn.neighbors import KDTree

            tree = KDTree(self.data)
            _, ind = tree.query(self.data, k=self.k + 1)
            indices = ind[:, 1:]
            graphList = []
            for node_idx in range(self.data.shape[0]):
                for neighbor_idx in np.arange(0, indices.shape[1]):
                    graphList.append((node_idx, indices[node_idx][neighbor_idx]))
            print("%.4f neighbors per cell on average." % (len(graphList) / self.data.shape[0]))

        elif self.distType == "kneighbors_graph":
            from sklearn.neighbors import kneighbors_graph

            adjacency = kneighbors_graph(
                self.data,
                n_neighbors=self.k,
                mode="connectivity",
                include_self=False,
            ).toarray()
            graphList = []
            for node_idx in range(self.data.shape[0]):
                indices = np.where(adjacency[node_idx] == 1)[0]
                for neighbor_idx in np.arange(0, len(indices)):
                    graphList.append((node_idx, indices[neighbor_idx]))
            print("%.4f neighbors per cell on average." % (len(graphList) / self.data.shape[0]))

        elif self.distType == "Radius":
            from sklearn.neighbors import NearestNeighbors

            nbrs = NearestNeighbors(radius=self.rad_cutoff).fit(self.data)
            distances, indices = nbrs.radius_neighbors(self.data, return_distance=True)
            graphList = []
            for node_idx in range(indices.shape[0]):
                for neighbor_idx in range(indices[node_idx].shape[0]):
                    if distances[node_idx][neighbor_idx] > 0:
                        graphList.append((node_idx, indices[node_idx][neighbor_idx]))
            print("%.4f neighbors per cell on average." % (len(graphList) / self.data.shape[0]))

        elif self.distType in dist_list:
            graphList = []
            for node_idx in range(self.data.shape[0]):
                tmp = self.data[node_idx, :].reshape(1, -1)
                distMat = distance.cdist(tmp, self.data, self.distType)
                res = distMat.argsort()[: self.k + 1]
                tmpdist = distMat[0, res[0][1 : self.k + 1]]
                boundary = np.mean(tmpdist) + np.std(tmpdist)
                for neighbor_idx in np.arange(1, self.k + 1):
                    if distMat[0, res[0][neighbor_idx]] <= boundary:
                        graphList.append((node_idx, res[0][neighbor_idx]))
                print("%.4f neighbors per cell on average." % (len(graphList) / self.data.shape[0]))

        else:
            raise ValueError(
                f"{self.distType!r} does not support. Disttype must in {dist_list}"
            )

        return graphList

    def List2Dict(self, graphList):
        """Convert the edge list to a NetworkX adjacency dictionary."""

        graphdict = {}
        tdict = {}
        for edge in graphList:
            end1 = edge[0]
            end2 = edge[1]
            tdict[end1] = ""
            tdict[end2] = ""
            if end1 in graphdict:
                tmplist = graphdict[end1]
            else:
                tmplist = []
            tmplist.append(end2)
            graphdict[end1] = tmplist

        for idx in range(self.data.shape[0]):
            if idx not in tdict:
                graphdict[idx] = []

        return graphdict

    def mx2SparseTensor(self, mx):
        """Convert a SciPy sparse matrix to a PyTorch SparseTensor."""

        mx = mx.tocoo().astype(np.float32)
        row = torch.from_numpy(mx.row).to(torch.long)
        col = torch.from_numpy(mx.col).to(torch.long)
        values = torch.from_numpy(mx.data)
        adj = SparseTensor(row=row, col=col, value=values, sparse_sizes=mx.shape)
        return adj.t()

    def pre_graph(self, adj):
        """Apply the stMIMS graph normalization procedure."""

        adj = sp.coo_matrix(adj)
        adj_ = adj + sp.eye(adj.shape[0])
        rowsum = np.array(adj_.sum(1))
        degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
        adj_normalized = (
            adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
        )

        return self.mx2SparseTensor(adj_normalized)

    def main(self):
        adj_mtx = self.graph_computing()
        graphdict = self.List2Dict(adj_mtx)
        adj_org = nx.adjacency_matrix(nx.from_dict_of_lists(graphdict))

        adj_pre = adj_org
        adj_pre = adj_pre - sp.dia_matrix(
            (adj_pre.diagonal()[np.newaxis, :], [0]),
            shape=adj_pre.shape,
        )
        adj_pre.eliminate_zeros()

        adj_norm = self.pre_graph(adj_pre)
        adj_label = adj_pre + sp.eye(adj_pre.shape[0])
        adj_label = torch.FloatTensor(adj_label.toarray())
        norm = adj_pre.shape[0] * adj_pre.shape[0] / float(
            (adj_pre.shape[0] * adj_pre.shape[0] - adj_pre.sum()) * 2
        )

        graph_dict = {
            "adj_norm": adj_norm,
            "adj_label": adj_label,
            "norm_value": norm,
        }
        return graph_dict
