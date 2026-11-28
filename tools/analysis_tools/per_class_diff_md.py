#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the per-class accuracy diff report (Markdown) between the
baseline model and the improved model.

Inputs are the two JSON files produced by ``PerClassAccMetric`` during
training (``per_class_acc_best.json`` / ``per_class_acc_last.json``).
A directory is also accepted: ``per_class_acc_best.json`` inside it will
be used (falling back to ``per_class_acc_last.json``).

Usage::

    python3 tools/analysis_tools/per_class_diff_md.py \
        --ours   work_dirs/ucf101_slowfast_r50_8xb8-4x16x1-256e_kinetics400-rgb/20261103_224534 \
        --baseline work_dirs/ucf101_slowfast_r50_8xb8-4x16x1-256e_kinetics400-rgb/20261104_115753 \
        --out 差异分析.md

Output table columns:
    动作类别(英文) | 动作类别(中文) | 基线准确率 | 提升后准确率 | 准确率变化
Rows are sorted by |delta| (largest first).
"""
import argparse
import json
import os
import sys

# ---------------------------------------------------------------------------
# UCF101 class names: English -> Chinese
# (keyed by English name so it is independent of the classInd.txt ordering)
# ---------------------------------------------------------------------------
UCF101_ZH = {
    'ApplyEyeMakeup': '化眼妆',
    'ApplyLipstick': '涂口红',
    'Archery': '射箭',
    'BabyCrawling': '婴儿爬行',
    'BalanceBeam': '平衡木',
    'BandMarching': '乐队行进',
    'BaseballPitch': '棒球投球',
    'Basketball': '篮球运球',
    'BasketballDunk': '篮球扣篮',
    'BenchPress': '卧推',
    'Biking': '骑自行车',
    'Billiards': '打台球',
    'BlowDryHair': '吹干头发',
    'BlowingCandles': '吹蜡烛',
    'BodyWeightSquats': '徒手深蹲',
    'Bowling': '打保龄球',
    'BoxingPunchingBag': '拳击(打沙袋)',
    'BoxingSpeedBag': '拳击(打速度球)',
    'BreastStroke': '蛙泳',
    'BrushingTeeth': '刷牙',
    'CleanAndJerk': '挺举',
    'CliffDiving': '悬崖跳水',
    'CricketBowling': '板球投球',
    'CricketShot': '板球击球',
    'CuttingInKitchen': '厨房切菜',
    'Diving': '跳板跳水',
    'Drumming': '打鼓',
    'Fencing': '击剑',
    'FieldHockeyPenalty': '曲棍球点球',
    'FloorGymnastics': '自由体操',
    'FrisbeeCatch': '接飞盘',
    'FrontCrawl': '自由泳',
    'GolfSwing': '高尔夫挥杆',
    'Haircut': '理发',
    'Hammering': '锤打',
    'HammerThrow': '掷链球',
    'HandstandPushups': '倒立撑',
    'HandstandWalking': '倒立行走',
    'HeadMassage': '头部按摩',
    'HighJump': '跳高',
    'HorseRace': '赛马',
    'HorseRiding': '骑马',
    'HulaHoop': '转呼啦圈',
    'IceDancing': '冰上舞蹈',
    'JavelinThrow': '掷标枪',
    'JugglingBalls': '抛接球杂耍',
    'JumpingJack': '开合跳',
    'JumpRope': '跳绳',
    'Kayaking': '皮划艇',
    'Knitting': '编织',
    'LongJump': '跳远',
    'Lunges': '箭步蹲',
    'MilitaryParade': '阅兵',
    'Mixing': '搅拌',
    'MoppingFloor': '拖地',
    'Nunchucks': '双节棍',
    'ParallelBars': '双杠',
    'PizzaTossing': '抛比萨饼',
    'PlayingCello': '拉大提琴',
    'PlayingDaf': '演奏达夫鼓',
    'PlayingDhol': '演奏多尔鼓',
    'PlayingFlute': '吹长笛',
    'PlayingGuitar': '弹吉他',
    'PlayingPiano': '弹钢琴',
    'PlayingSitar': '弹西塔琴',
    'PlayingTabla': '演奏塔布拉鼓',
    'PlayingViolin': '拉小提琴',
    'PoleVault': '撑杆跳',
    'PommelHorse': '鞍马',
    'PullUps': '引体向上',
    'Punch': '出拳',
    'PushUps': '俯卧撑',
    'Rafting': '漂流',
    'RockClimbingIndoor': '室内攀岩',
    'RopeClimbing': '爬绳',
    'Rowing': '划船',
    'SalsaSpin': '萨尔萨舞旋转',
    'ShavingBeard': '刮胡子',
    'Shotput': '推铅球',
    'SkateBoarding': '滑板',
    'Skiing': '滑雪',
    'Skijet': '摩托艇',
    'SkyDiving': '高空跳伞',
    'SoccerJuggling': '足球颠球',
    'SoccerPenalty': '足球点球',
    'StillRings': '吊环',
    'SumoWrestling': '相扑摔跤',
    'Surfing': '冲浪',
    'Swing': '荡秋千',
    'TableTennisShot': '乒乓球',
    'TaiChi': '太极拳',
    'TennisSwing': '网球挥拍',
    'ThrowDiscus': '掷铁饼',
    'TrampolineJumping': '蹦床',
    'Typing': '打字',
    'UnevenBars': '高低杠',
    'VolleyballSpiking': '排球扣球',
    'WalkingWithDog': '遛狗',
    'WallPushups': '靠墙俯卧撑',
    'WritingOnBoard': '板书',
    'YoYo': '玩悠悠球',
}

# ---------------------------------------------------------------------------
# HMDB51 class names: English -> Chinese
# ---------------------------------------------------------------------------
HMDB51_ZH = {
    'brush_hair': '梳头',
    'cartwheel': '侧手翻',
    'catch': '接住物体',
    'chew': '咀嚼',
    'clap': '拍手',
    'climb': '攀爬',
    'climb_stairs': '爬楼梯',
    'dive': '跳水/俯冲',
    'draw_sword': '拔剑',
    'dribble': '运球',
    'drink': '喝水',
    'eat': '吃东西',
    'fall_floor': '摔倒在地',
    'fencing': '击剑',
    'flic_flac': '后手翻',
    'golf': '打高尔夫',
    'handstand': '倒立',
    'hit': '击打',
    'hug': '拥抱',
    'jump': '跳跃',
    'kick': '踢腿',
    'kick_ball': '踢球',
    'kiss': '亲吻',
    'laugh': '大笑',
    'pick': '捡东西',
    'pour': '倒水',
    'pullup': '引体向上',
    'punch': '出拳',
    'push': '推',
    'pushup': '俯卧撑',
    'ride_bike': '骑自行车',
    'ride_horse': '骑马',
    'run': '跑步',
    'shake_hands': '握手',
    'shoot_ball': '投篮',
    'shoot_bow': '射箭',
    'shoot_gun': '开枪射击',
    'sit': '坐下',
    'situp': '仰卧起坐',
    'smile': '微笑',
    'smoke': '抽烟',
    'somersault': '翻筋斗',
    'stand': '站起',
    'swing_baseball': '棒球挥棒',
    'sword': '挥剑',
    'sword_exercise': '剑术练习',
    'talk': '说话',
    'throw': '投掷',
    'turn': '转身',
    'walk': '走路',
    'wave': '挥手',
}

ZH_ALL = {**UCF101_ZH, **HMDB51_ZH}


def parse_label_file(label_file):
    """Parse a classInd file and return {0-based_label: class_name}.

    Class names are collected in file order (skipping corrupted entries
    such as `2 brush_hair.rar`) and assigned to labels sequentially, which
    matches the annotation files actually used for training/validation.
    """
    ordered_names = []
    with open(label_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            name = parts[1].strip()
            if name.lower().endswith('.rar'):
                continue
            ordered_names.append(name)
    return {i: name for i, name in enumerate(ordered_names)}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate a per-class accuracy diff report (Markdown).')
    parser.add_argument(
        '--ours', required=True,
        help='improved model: JSON file or the run directory that '
        'contains per_class_acc_best.json')
    parser.add_argument(
        '--baseline', required=True,
        help='baseline model: JSON file or the run directory that '
        'contains per_class_acc_best.json')
    parser.add_argument(
        '--out', default='差异分析.md',
        help='output Markdown file path. Defaults to 差异分析.md.')
    parser.add_argument(
        '--train-ann',
        default='/mnt/data/UCF101/ucf101_train_split_1_videos.txt',
        help='training annotation file (`<path> <label>` per line) used to '
        'count the per-class TRAINING sample numbers. Pass an empty '
        'string to disable.')
    parser.add_argument(
        '--label-file', default=None,
        help='optional classInd file to re-map class names by label id '
        '(recommended for HMDB51, whose classInd.txt contains corrupted '
        '".rar" entries).')
    return parser.parse_args()


def count_train_per_class(ann_file, num_classes):
    """Count per-class sample numbers from a training annotation file."""
    counts = [0] * num_classes
    with open(ann_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(None, 1)
            if len(parts) != 2:
                continue
            label = int(parts[1])
            if 0 <= label < num_classes:
                counts[label] += 1
    return counts


def load_per_class(path):
    """Load a per-class result JSON; accept a file or a run directory."""
    if os.path.isdir(path):
        for name in ('per_class_acc_best.json', 'per_class_acc_last.json'):
            candidate = os.path.join(path, name)
            if os.path.exists(candidate):
                path = candidate
                break
        else:
            raise FileNotFoundError(
                f'no per_class_acc_*.json found in directory: {path}')
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f), path


def fmt_pct(x):
    return f'{x * 100:.2f}%'


def fmt_delta(x):
    return f'{x * 100:+.2f}%'


def main():
    args = parse_args()
    ours, ours_path = load_per_class(args.ours)
    base, base_path = load_per_class(args.baseline)

    # optionally re-map class names by label id (fixes corrupted names
    # stored in the JSON, e.g. HMDB51 "brush_hair.rar")
    label_names = None
    if args.label_file:
        label_names = parse_label_file(args.label_file)

    dataset = 'HMDB51' if ours['num_classes'] == 51 else 'UCF101'

    rows = []
    for k, o in ours['per_class'].items():
        b = base['per_class'].get(k)
        if b is None:
            print(f'WARNING: class {k} missing in baseline, skipped.',
                  file=sys.stderr)
            continue
        en = o['class_name']
        if label_names is not None and int(k) in label_names:
            en = label_names[int(k)]
        rows.append({
            'class_id': int(k),
            'en': en,
            'zh': ZH_ALL.get(en, ''),
            'num': o['num_samples'],
            'train': None,  # filled below if --train-ann is given
            'base': b['acc'],
            'ours': o['acc'],
            'delta': o['acc'] - b['acc'],
        })

    # per-class TRAINING sample numbers
    train_counts = None
    if args.train_ann:
        if not os.path.exists(args.train_ann):
            print(f'WARNING: train annotation file not found: '
                  f'{args.train_ann}, train counts will be "-".',
                  file=sys.stderr)
        else:
            train_counts = count_train_per_class(
                args.train_ann, ours['num_classes'])
            for r in rows:
                r['train'] = train_counts[r['class_id']]

    # sort by |delta|, largest first; ties broken by class id
    rows.sort(key=lambda r: (-abs(r['delta']), r['class_id']))

    improved = sum(1 for r in rows if r['delta'] > 1e-9)
    degraded = sum(1 for r in rows if r['delta'] < -1e-9)
    unchanged = len(rows) - improved - degraded

    lines = []
    lines.append(f'# 每类别准确率差异分析（{dataset} 验证集）')
    lines.append('')
    lines.append('## 总体结果')
    lines.append('')
    lines.append('| 指标 | 基线模型 | 本方法 | 变化 |')
    lines.append('|---|---|---|---|')
    lines.append(
        f"| 整体 Top-1 准确率 | {fmt_pct(base['overall_top1'])} "
        f"| {fmt_pct(ours['overall_top1'])} "
        f"| {fmt_delta(ours['overall_top1'] - base['overall_top1'])} |")
    lines.append(
        f"| 类别平均准确率 (mean class acc) | {fmt_pct(base['mean_class_acc'])} "
        f"| {fmt_pct(ours['mean_class_acc'])} "
        f"| {fmt_delta(ours['mean_class_acc'] - base['mean_class_acc'])} |")
    lines.append(
        f"| 验证视频数 | {base['num_videos']} | {ours['num_videos']} | - |")
    lines.append('')
    lines.append(
        f'逐类变化统计（共 {len(rows)} 类）：提升 **{improved}** 类、'
        f'下降 **{degraded}** 类、持平 **{unchanged}** 类。'
        '下表按准确率变化的**绝对值从大到小**排序。')
    lines.append('')
    lines.append('## 每类别准确率对比')
    lines.append('')
    lines.append('样本数格式为 **train/test**：训练集视频数 / 验证集视频数'
                 '（准确率在验证集上计算）。')
    lines.append('')
    lines.append('| 排名 | 动作类别(英文) | 动作类别(中文) | '
                 '样本数(train/test) | 基线准确率 | 提升后准确率 | 准确率变化 |')
    lines.append('|---:|---|---|---:|---:|---:|---:|')
    for rank, r in enumerate(rows, 1):
        zh = r['zh'] if r['zh'] else '-'
        num = (f"{r['train']}/{r['num']}"
               if r['train'] is not None else f"-/{r['num']}")
        lines.append(
            f"| {rank} | {r['en']} | {zh} | {num} "
            f"| {fmt_pct(r['base'])} | {fmt_pct(r['ours'])} "
            f"| {fmt_delta(r['delta'])} |")
    lines.append('')

    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print(f'Report written to: {args.out}')
    print(f'  ours     : {ours_path}  (top1 {fmt_pct(ours["overall_top1"])})')
    print(f'  baseline : {base_path}  (top1 {fmt_pct(base["overall_top1"])})')
    print(f'  classes  : {len(rows)} (improved {improved}, '
          f'degraded {degraded}, unchanged {unchanged})')


if __name__ == '__main__':
    main()
