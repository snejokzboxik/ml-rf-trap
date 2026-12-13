"""Bounded PRNG sequence matching; never infers a proposal denominator.

Replaying uniform proposals does not run FEM or reconstruct missing outcomes.
Matched source indices are partial provenance, not total attempted configurations.
"""
from common import *

def main():
    d,X,y,tr,te=load_data(); rows=[]; mapping=[]; limit=50000
    for seed,g in d.groupby('seed',sort=False):
        candidates=np.random.default_rng(int(seed)).uniform(-500e-6,500e-6,(limit,8))
        lookup={value:i for i,value in enumerate(candidates[:,0])}
        matched=[]
        for ridx,row in g.iterrows():
            v=y[ridx]; ix=lookup.get(v[0])
            if ix is not None and np.array_equal(candidates[ix],v):
                matched.append(ix+1); mapping.append(dict(merged_sample_id=int(row.sample_id),seed=int(seed),matched_proposal_index_1based=ix+1))
        rows.append(dict(seed=int(seed),accepted_rows_retained=len(g),searched_proposal_prefix=limit,
            exact_eight_coordinate_matches=len(matched),minimum_matched_index=min(matched) if matched else None,
            maximum_matched_index=max(matched) if matched else None,
            unrepresented_prefix_indices=max(matched)-len(set(matched)) if matched else None,
            attempted_denominator_recovered=False,
            caution='Unrepresented draws can be rejected, unretained, not computed, or excluded by merge filtering. End-of-run metadata absent; no acceptance rate inferred.'))
    csv_out(BASE/'results/acceptance_audit/prng_sequence_audit.csv',rows)
    csv_out(BASE/'results/acceptance_audit/prng_matched_source_indices.csv',mapping)
    log('I bounded PRNG provenance audit complete; no FEM and no inferred original acceptance rate')

if __name__=='__main__': main()
