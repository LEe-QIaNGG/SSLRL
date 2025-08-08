import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow.python.lib.io import tf_record
from tensorflow.core.util import event_pb2
import re

def extract_best_reward_from_tfevent(tfevent_path):
    """
    从tfevent文件中提取best_reward的最后step值
    """
    best_rewards = []
    
    try:
        # 使用tf_record读取tfevent文件
        for event in tf_record.tf_record_iterator(tfevent_path):
            # 解析event
            event_proto = event_pb2.Event.FromString(event)
            
            # 检查是否有summary
            if event_proto.HasField('summary'):
                summary = event_proto.summary
                
                # 遍历summary中的值
                for value in summary.value:
                    # 检查是否是best_reward
                    if value.tag == 'info/best_reward':
                        # 获取step值
                        step = event_proto.step
                        # 获取reward值
                        if value.HasField('simple_value'):
                            reward = value.simple_value
                            best_rewards.append((step, reward))
                        break
    
    except Exception as e:
        print(f"读取文件 {tfevent_path} 时出错: {e}")
        return None
    
    # 返回最后一个best_reward值
    if best_rewards:
        return best_rewards[-1]  # 返回(step, reward)元组
    return None

def find_tfevent_files(base_path):
    """
    在指定路径下查找所有tfevent文件
    """
    tfevent_files = []
    
    # 查找数字文件夹
    for item in os.listdir(base_path):
        item_path = os.path.join(base_path, item)
        seed_list = [0,42]
        if os.path.isdir(item_path) and item.isdigit() and int(item) in seed_list:
            # 在数字文件夹中查找所有子文件夹
            for subdir in os.listdir(item_path):
                # 排除以baseline开头的文件夹
                if subdir.startswith('baseline'):
                    continue
                    
                subdir_path = os.path.join(item_path, subdir)
                if os.path.isdir(subdir_path):
                    # 查找tfevent文件
                    tfevent_pattern = os.path.join(subdir_path, "events.out.tfevents.*")
                    found_files = glob.glob(tfevent_pattern)
                    tfevent_files.extend(found_files)
    
    return tfevent_files

def analyze_best_rewards(base_path):
    """
    分析指定路径下所有tfevent文件中的best_reward
    """
    print(f"正在分析路径: {base_path}")
    
    # 查找所有tfevent文件
    tfevent_files = find_tfevent_files(base_path)
    print(f"找到 {len(tfevent_files)} 个tfevent文件")
    
    # 提取best_reward值
    best_reward_values = []
    successful_files = 0
    
    for tfevent_file in tfevent_files:
        print(f"正在处理: {tfevent_file}")
        result = extract_best_reward_from_tfevent(tfevent_file)
        
        if result is not None:
            step, reward = result
            best_reward_values.append(reward)
            successful_files += 1
            print(f"  最后step: {step}, best_reward: {reward}")
        else:
            print(f"  未找到best_reward数据")
    
    print(f"\n成功处理 {successful_files} 个文件")
    
    if best_reward_values:
        # 计算统计信息
        rewards_array = np.array(best_reward_values)
        mean_reward = np.mean(rewards_array)
        var_reward = np.var(rewards_array)
        std_reward = np.std(rewards_array)
        
        print(f"\n统计结果:")
        print(f"样本数量: {len(best_reward_values)}")
        print(f"平均值: {mean_reward:.4f}")
        print(f"方差: {var_reward:.4f}")
        print(f"标准差: {std_reward:.4f}")
        print(f"最小值: {np.min(rewards_array):.4f}")
        print(f"最大值: {np.max(rewards_array):.4f}")
        
        return {
            'count': len(best_reward_values),
            'mean': mean_reward,
            'variance': var_reward,
            'std': std_reward,
            'min': np.min(rewards_array),
            'max': np.max(rewards_array),
            'values': best_reward_values
        }
    else:
        print("未找到任何best_reward数据")
        return None

if __name__ == "__main__":
    # 指定要分析的路径
    base_path = "log/Seaquest-ram-v4/framework_test"
    
    # 检查路径是否存在
    if not os.path.exists(base_path):
        print(f"路径不存在: {base_path}")
    else:
        # 分析best_reward
        results = analyze_best_rewards(base_path)
        
        if results:
            print(f"\n详细结果:")
            print(f"所有best_reward值: {results['values']}")
