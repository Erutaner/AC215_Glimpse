"""Export every attempt, separating smoke from full results; never choose best scores."""
import argparse
import csv
import json
from pathlib import Path

MODELS = ['clip-vit-b32','clip-vit-l14','openclip-vit-b32-laion2b','siglip-vit-b16']
COUNTS = {'textcaps-smoke100':(100,500), 'textcaps-dev':(2196,10973), 'coco-karpathy5k':(5000,25010)}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(root, phase):
    output, seen = [], set()
    for marker in sorted(root.rglob('completion.json')):
        status = read(marker)
        if status['phase'] != phase:
            continue
        model, dataset = status['model'], status['dataset']
        seen.add((model,dataset))
        row = {**status, 'local_directory':str(marker.parent), 'n_images':COUNTS[dataset][0],
               'n_captions':COUNTS[dataset][1], 't2i_gallery':COUNTS[dataset][0], 'i2t_gallery':COUNTS[dataset][1]}
        runtime_path = marker.parent/'runtime.json'
        if status['status'] == 'complete':
            if not runtime_path.exists():
                row['status'] = 'incomplete-download'
            else:
                runtime = read(runtime_path)
                results = [read(p) for p in marker.parent.glob('REMOTE-*.json')]
                if len(results) != 1:
                    row['status'] = 'incomplete-download'
                else:
                    result = results[0]
                    if (result['n_images'],result['n_captions']) != COUNTS[dataset] or result['model'] != model:
                        raise ValueError(f'Model/gallery identity mismatch: {marker.parent}')
                    if not (marker.parent/result['ranks_file']).exists():
                        row['status'] = 'incomplete-download'
                    for key in ['n_images','n_captions','encoder_fingerprint','dataset_fingerprint','seed','n_boot','ci_method','checkpoint']:
                        row[key] = result[key]
                    row['checkpoint'] = result['checkpoint'] or 'base'
                    for key, value in result['timing_s'].items():
                        row['timing_'+key] = value
                    for direction in ['t2i','i2t']:
                        for metric, value in result[direction].items():
                            if isinstance(value,dict):
                                row[f'{direction}_{metric}'] = value['value']
                                row[f'{direction}_{metric}_ci_low'],row[f'{direction}_{metric}_ci_high'] = value['ci']
                            elif metric == 'medR':
                                row[f'{direction}_{metric}'] = value
                    for key in ['gpu','cuda','machine_type','container_image','precision','manifest_sha256',
                                'architecture','pretrained','cuda_peak_allocated_bytes','peak_host_rss_bytes']:
                        row[key] = runtime.get(key)
                    row['model_assets'] = json.dumps(runtime['model_assets'],sort_keys=True)
                    row['worker_wall_seconds'] = runtime['wall_seconds']
                    hardware = marker.parent/'hardware.txt'
                    row['gpu_hardware'] = hardware.read_text().strip() if hardware.exists() else ''
        output.append(row)
    datasets = ['textcaps-smoke100'] if phase=='smoke' else ['textcaps-dev','coco-karpathy5k']
    for dataset in datasets:
        for model in MODELS:
            if (model,dataset) not in seen:
                images,captions = COUNTS[dataset]
                output.append(dict(phase=phase,model=model,dataset=dataset,status='not-received',
                                   n_images=images,n_captions=captions,t2i_gallery=images,i2t_gallery=captions))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',required=True,type=Path)
    p.add_argument('--out-dir',required=True,type=Path)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True,exist_ok=True)
    for phase in ['smoke','full']:
        data = rows(args.results_root,phase)
        fields = sorted(set().union(*(row.keys() for row in data)))
        with (args.out_dir/f'comparison-{phase}.csv').open('w',newline='',encoding='utf-8') as stream:
            writer = csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
        (args.out_dir/f'comparison-{phase}.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print('Exported smoke and full separately. Recalls/MRR and their CIs are fractions; medR is rank.')


if __name__=='__main__':
    main()
