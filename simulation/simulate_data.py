import argparse
import os
import pickle
import random
import re
import shutil
import subprocess
import numpy.random as npr
from dendropy.simulate import treesim
from ete3 import Tree
from Bio import SeqIO
from pathlib import Path
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq
from numpy.random import normal
import numpy as np

ROOT = os.path.dirname(__file__)

INDEL_path = 'toolbins'
def get_evo_model_str(model_name, base, evo_params, indel_rate, alpha, gapfile=None):
    if indel_rate == 0.0:
        c = """
[MODEL]    %smodel      //  Evolutionary models are defined in [MODEL] blocks.
  [submodel]  %s %s 	//  HKY, evo_params
  [statefreq] %s       	//  pi_T=0.1, pi_C=0.2, pi_A=0.3, pi_G=0.4
  [rates] 0 %s 4
  [indelrate] %s       //  insertion rate = 0.08 relative to substitution rate of 1

        """ % (model_name, model_name, evo_params, base, alpha, indel_rate)
    else:
        c = """
[MODEL]    %smodel      //  Evolutionary models are defined in [MODEL] blocks.
  [submodel]  %s %s 	//  GTR: TC;TA;TG;CA;CG;AG;(a,b,c,d,e, f=1,)
  [statefreq] %s       	//  pi_T=0.1, pi_C=0.2, pi_A=0.3, pi_G=0.4
  [rates] 0 %s 4
  [indelmodel]  USER %s //  User-Defined Distribution
  [indelrate] %s       //  insertion rate = 0.08 relative to substitution rate of 1

        """ % (model_name, model_name, evo_params, base, alpha, gapfile, indel_rate)
    return c

def Indel_str(base_freq, evo_model, evo_params, indel_rate, alpha, INDEL_tree_str, INDEL_partition_str, savepath, gapfile=None):
    control1 = """[TYPE] NUCLEOTIDE 1  
    """
    control2 = """
[SETTINGS]
  [ancestralprint] NEW                          // NEW, SAME or FALSE
  [output] FASTA                               // FASTA, NEXUS, PHYLIP or PHYLIPT
  [EVOLVE]
  background 1 res
"""
    model_str = get_evo_model_str(evo_model, base_freq, evo_params, indel_rate, alpha, gapfile)
    control_file_k = control1 + model_str + INDEL_tree_str + INDEL_partition_str + control2
    with open(savepath, 'w') as f:
        f.write(control_file_k)
    
# Read list to memory
def read_list(listfile):
    # for reading also binary mode is important
    with open(listfile, "rb") as fp:
        n_list = pickle.load(fp)
        return n_list


def scaleBranch(list_of_rates, list_of_times):
    new_length = 0.0
    for i in range(1, len(list_of_times)):
        new_length += list_of_rates[i - 1] * (list_of_times[i] - list_of_times[i - 1])
    return new_length


def rescale_tree_diam(t, scale):
    diam = tree_diam(t)
    for node in t.traverse("postorder"):
        if node.is_root():
            pass
        else:
            node.dist = node.dist * scale / diam
    return t

def rescale_tree_height(ete_tree, tree_height):
    max_dist = max(ete_tree.get_distance(leaf) for leaf in ete_tree)
    scaling_factor = tree_height / max_dist
    for node in ete_tree.traverse():
        node.dist *= scaling_factor
    return ete_tree

def tree_diam(t):
    distances = {}
    for i, leaf1 in enumerate(t):
        if i == 0:
            A = leaf1
        distances[(A, leaf1)] = A.get_distance(leaf1)
    B = max(distances, key=distances.get)[1]
    distances = {}
    for i, leaf1 in enumerate(t):
        distances[(B, leaf1)] = B.get_distance(leaf1)
    diam = max(distances.values())
    return diam


def sample_scale_diams(dms):
    mean = random.sample(dms, 1)[0]
    scale = normal(loc=mean, scale=mean / 10)
    if scale > 0.02:
        return scale
    else:
        return 0.02
    
def sample_scale_alpha(scales):
    mean = random.sample(scales, 1)[0]
    scale = np.random.normal(loc=mean, scale=mean / 10)
    return max(scale, 0.05)

def _fmt(m):
        x = float(m.group(1))
        return f':{x:.10f}'

def tree_deviation(t, rate_small, multiplier_small,
                    rate_big, multiplier_big, minimum_value, use_bl=True):
    rates = dict()
    rates[t.get_tree_root()] = 1.0  # t: ete3 tree
    number_of_small_changes_per_branch = dict()
    number_of_big_changes_per_branch = dict()
    average_dist = 0.0
    n_branches = 0
    for n in t.traverse(strategy="preorder"):
        if n != t.get_tree_root():
            d = n.dist
            average_dist += d
            n_branches += 1

    average_dist = average_dist / n_branches

    for n in t.traverse(strategy="preorder"):
        if n != t.get_tree_root():
            d = n.dist
            normalizing_factor = 1.0
            if use_bl:
                d = n.dist
                normalizing_factor = 1.0
            else:
                d = average_dist
                normalizing_factor = n.dist / average_dist
            event_time = 0.0
            list_of_rates = list()
            list_of_times = list()
            list_of_rates.append(rates[n.up])
            list_of_times.append(0.0)
            latest = 0.0
            rate_multiplier = 1.0
            number_of_small_changes_per_branch[n] = 0
            number_of_big_changes_per_branch[n] = 0
            while event_time < d:
                t_small = npr.exponential(scale=rate_small)
                t_big = npr.exponential(scale=rate_big)
                if t_small < t_big:
                    event_time = latest + t_small
                    rate_multiplier = npr.lognormal(mean=0, sigma=multiplier_small)
                    number_of_small_changes_per_branch[n] += 1
                else:
                    event_time = latest + t_big
                    rate_multiplier = npr.lognormal(mean=0, sigma=multiplier_big)
                    number_of_big_changes_per_branch[n] += 1
                if event_time < d:
                    list_of_times.append(event_time * normalizing_factor)
                    latest_rate = list_of_rates[-1]
                    list_of_rates.append(latest_rate * rate_multiplier)
                latest = event_time
            list_of_times.append(d * normalizing_factor)
            # We've generated all the change points along the branch, let's scale the branch accordingly.
            new_branch_length = scaleBranch(list_of_rates, list_of_times)
            n.dist = new_branch_length
            # Let's set the rate for the current node
            rates[n] = list_of_rates[-1]
    return t


def simulateTree(
    numtips,
    outname,
    diams,
    use_bl,
    rate_small,
    multiplier_small,
    rate_big,
    multiplier_big,
    minimum_value,
):
    scale = sample_scale_diams(diams)
    # birth-death # using dendropy
    t = treesim.birth_death_tree(
        birth_rate=1.0, death_rate=0.5, num_extant_tips=numtips
    )
    t.write(path=outname, schema="newick", suppress_rooting=True)
    t = Tree(outname)  # ETE3 tree
    t = tree_deviation(t, rate_small, multiplier_small,
                rate_big, multiplier_big, minimum_value, use_bl=use_bl)

    t = rescale_tree_diam(t, scale=scale)   # rescale to empirical diameters distribution
    # Additional tree traversal: we do not want branch lengths under some value.
    for n in t.traverse(strategy="preorder"):
        if n.is_root():
            pass
        else:
            if n.dist < minimum_value and n.is_leaf():
                while n.dist < minimum_value:
                    n.dist = normal(loc=minimum_value, scale=0.005)

    t.write(format=1, outfile=outname)

def simulateTree2(    
    numtips,
    outname,
    height,
    rate_small,
    multiplier_small,
    rate_big,
    multiplier_big,
    minimum_value
    ):
    # birth-death # using dendropy
    t = treesim.birth_death_tree(
        birth_rate=1.0, death_rate=0.5, num_extant_tips=numtips
    )
    t.write(path=outname, schema="newick", suppress_rooting=True)
    t = Tree(outname)  # ETE3 tree
    t = tree_deviation(t, rate_small, multiplier_small,
                rate_big, multiplier_big, minimum_value, use_bl=True)
    t = rescale_tree_height(t, height)
    # Additional tree traversal: we do not want branch lengths under some value.
    for n in t.traverse(strategy="preorder"):
        if n.is_root():
            pass
        else:
            if n.dist < minimum_value and n.is_leaf():
                while n.dist < minimum_value:
                    n.dist = normal(loc=minimum_value, scale=0.005)

    t.write(format=1, outfile=outname)


def simulateMSA(indel_rate, control_path, msa_path, gene_tree_str, outdir_pre, evo_model, rootlen, alpha):
        INDEL_tree_str = '\n'
        INDEL_partition_str = '[PARTITIONS] background\n'
        num_pat = re.compile(r':([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)')
        new_newick_str = num_pat.sub(_fmt, gene_tree_str)
        INDEL_tree_str += f"[TREE] t1 {new_newick_str}\n"
        INDEL_partition_str += f"  [t1 {evo_model}model {rootlen}]\n"

        # simulate DNA sequences
        copy_gap_distribution = os.path.join(outdir_pre, 'medium-gap.txt')
        if indel_rate > 0:
            shutil.copy('data_distribution/medium-gap.txt', copy_gap_distribution)
            Indel_str(pi_str, evo_model, evo_params, indel_rate, alpha, INDEL_tree_str, INDEL_partition_str, control_path, 'medium-gap.txt')
        else:
            Indel_str(pi_str, evo_model, evo_params, indel_rate, alpha, INDEL_tree_str, INDEL_partition_str, control_path)

        res = subprocess.run(
            f"{INDEL_path}/indelible",
            cwd=outdir_pre,            # run in this path 
            text=True,
            check=True,
            stdout=subprocess.PIPE,  
            stderr=subprocess.PIPE,
        )
        
        if os.path.exists(control_path):
            os.remove(control_path)
        if os.path.exists(copy_gap_distribution):
            os.remove(copy_gap_distribution)
        if os.path.exists(os.path.join(outdir_pre, 'LOG.txt')):
            os.remove(os.path.join(outdir_pre, 'LOG.txt'))
        if os.path.exists(os.path.join(outdir_pre, 'res_ANCESTRAL.fas')):
            os.remove(os.path.join(outdir_pre, 'res_ANCESTRAL.fas'))
        if os.path.exists(os.path.join(outdir_pre, 'res.fas')):  # not MSA
            os.remove(os.path.join(outdir_pre, 'res.fas'))
        if os.path.exists(os.path.join(outdir_pre, 'trees.txt')):
            os.remove(os.path.join(outdir_pre, 'trees.txt'))
        shutil.move(os.path.join(outdir_pre, 'res_TRUE.fas'), msa_path)  # true MSA

def has_duplicate_sequences(fasta_path):
    """Return True if the FASTA file contains identical sequences."""
    seqs = []
    for record in SeqIO.parse(fasta_path, "fasta"):
        seqs.append(str(record.seq))
    # Compare number of unique vs total sequences
    return len(seqs) != len(set(seqs))

def truncate_msa(input_fasta, output_fasta, L):
    out_records = []
    for rec in SeqIO.parse(input_fasta, "fasta"):
        s = str(rec.seq) 
        if len(s) >= L:
            s_new = s[:L]
        else:
            s_new = s
        out_records.append(SeqRecord(Seq(s_new), id=rec.id, description=rec.description))
    SeqIO.write(out_records, output_fasta, "fasta")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-n", "--nsamples", type=int, default=50, help="Number of samples to simulate"
    )
    parser.add_argument(
        "-t", "--ntips", type=int, default=30, help="Size of the trees to simulate"
    )
    parser.add_argument(
        "-o",
        "--outputtree",
        type=str,
        default="",
        help="path to the output directory were the .nwk tree files will be saved",
    )
    parser.add_argument(
        "-O",
        "--outputmsa",
        type=str,
        default="",
        help="path to the output directory were the fasta files will be saved",
    )
    parser.add_argument(
        "-i",
        "--indel",
        type=str,
        default="0.0",
        help="indel rate",
    )
    parser.add_argument(
        "--treetype",
        type=str,
        help="Simulation methods for the trees, 1 follow phylofromer diameters, 2 specify max tree height",
        default="1",
        choices=["1", "2"],
    )
    parser.add_argument("--verbose", type=str, default="false")
    args = parser.parse_args()
    numtips = args.ntips
    numsamples = args.nsamples
    indel_rate = float(args.indel)
    outdir1 = args.outputtree
    outdir2 = args.outputmsa
    tree_type = args.treetype
    verbose = args.verbose == "true"
    os.makedirs(outdir1, exist_ok=True)
    os.makedirs(outdir2, exist_ok=True)

    if tree_type == '2':
        numtips=list(range(10, 101,10))
        gene_tree_height_set = dict()
        for nt in numtips:
            gene_tree_height_set[nt] = np.log(nt) * 0.5
        gt_height = gene_tree_height_set[int(numtips)]
    # setting about tree simulation
    use_bl = True
    rate_small = 0.03  # scale parameter of small changes
    multiplier_small = 0.1  # variance of lognormal distribution from which are drawn small rate multipliers
    rate_big = 1.0  # scale parameter of large changes
    multiplier_big = 0.2  # variance of lognormal distribution from which are drawn large rate multipliers
    minimum_value = 0.001  # minimum allowed branch length
    hodiams = read_list(os.path.join(ROOT, "data_distribution", "hogenom_diams.txt"))
    raxdiams = read_list(os.path.join(ROOT, "data_distribution", "raxml_diams.txt")) * 10
    diams = hodiams + raxdiams
    diams = [item for item in diams if item > 0.02 and item < 15]

    # setting about sequence simulation
    MSA_L = 1024
    evo_model = 'GTR'  
    evo_params = '0.852 2.726 0.670 0.742 2.932 1.00'     # transition/transversion ratio # a b c d e f=1.0
    pi_str = "0.320 0.200 0.267 0.213"  # T,C,A,G
    # alpha value for gamma heterogenous
    alphas_path = Path("data_distribution") / "hogenom_alphas.txt"
    with alphas_path.open("rb") as f:
        alphas_list = pickle.load(f) 
    rep = 0
    for i in range(int(numsamples*2)):
        tree_path = os.path.join(outdir1, str(i) + "_" + str(numtips) + "_tips.nwk")
        msa_path = os.path.join(outdir2, str(i) + "_" + str(numtips) + "_tips.fasta")
        
        save_tree_path = os.path.join(outdir1, str(rep) + "_" + str(numtips) + "_tips.nwk")
        save_msa_path = os.path.join(outdir2, str(rep) + "_" + str(numtips) + "_tips.fasta")
        control_path = os.path.join(outdir2, "control.txt")
        if tree_type == '1':
            simulateTree(
                numtips=numtips,
                outname=tree_path,
                diams=diams,
                use_bl=use_bl,
                rate_small=rate_small,
                multiplier_small=multiplier_small,
                rate_big=rate_big,
                multiplier_big=multiplier_big,
                minimum_value=minimum_value,
            )
        else:
            simulateTree2(    
                numtips=numtips,
                outname=tree_path,
                height=gt_height,
                rate_small=rate_small,
                multiplier_small=multiplier_small,
                rate_big=rate_big,
                multiplier_big=multiplier_big,
                minimum_value=minimum_value,
            )
        gene_tree_str = open(tree_path, 'r').readlines()[0]
        alpha = sample_scale_alpha(alphas_list)
        simulateMSA(indel_rate, control_path, msa_path, gene_tree_str, outdir2, evo_model, MSA_L, alpha)
        # check if same sequences exist in the MSA, yes, do not use this sample
        if_dup = has_duplicate_sequences(msa_path)
        if not if_dup:  # no duplicate
            shutil.move(tree_path, save_tree_path)
            shutil.move(msa_path, save_msa_path)
            # if contain indels, we have to truncate the MSA to L
            if indel_rate > 0.0:
                truncate_msa(save_msa_path, save_msa_path, MSA_L)
            rep += 1
        else:
            # remove current tree and msa
            os.remove(tree_path)
            os.remove(msa_path)
        
        if rep >= numsamples:
            break

        
        

