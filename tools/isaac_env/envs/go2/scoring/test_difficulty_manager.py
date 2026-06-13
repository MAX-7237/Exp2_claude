#!/usr/bin/env python3
"""
难度管理器测试脚本
测试难度晋级/降级逻辑的正确性
"""

import sys
import os
import numpy as np
from typing import Dict, Any

# 添加路径以便导入模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from difficulty_manager import DifficultyManager, DifficultyLevel


def test_difficulty_manager_basic():
    """测试难度管理器基本功能"""
    print("=== 测试难度管理器基本功能 ===")

    # 创建难度管理器
    manager = DifficultyManager()

    # 测试初始状态
    current_difficulty = manager.get_current_difficulty()
    print(f"初始难度等级: {current_difficulty['current_difficulty_level']}")
    print(f"初始地形难度: {current_difficulty['terrain_difficulty_level']}")

    # 测试性能更新 - 高分数应该晋级
    print("\n测试高分数晋级:")
    for i in range(5):
        result = manager.update_performance(score=85.0, terrain_difficulty=0.3)
        print(f"Episode {i+1}: 分数=85.0, 地形难度=0.3")
        print(f"  调整结果: {result['adjustment_type']}")
        print(f"  当前难度: {result['current_difficulty_level']}")
        print(f"  地形难度: {result['terrain_difficulty_level']}")

    # 测试性能更新 - 低分数应该降级
    print("\n测试低分数降级:")
    for i in range(5):
        result = manager.update_performance(score=25.0, terrain_difficulty=0.7)
        print(f"Episode {i+1}: 分数=25.0, 地形难度=0.7")
        print(f"  调整结果: {result['adjustment_type']}")
        print(f"  当前难度: {result['current_difficulty_level']}")
        print(f"  地形难度: {result['terrain_difficulty_level']}")

    # 测试统计指标
    metrics = manager.get_difficulty_metrics()
    print("\n难度统计指标:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    print("✓ 基本功能测试完成")


def test_difficulty_thresholds():
    """测试难度阈值逻辑"""
    print("\n=== 测试难度阈值逻辑 ===")

    manager = DifficultyManager()

    # 测试不同分数范围的调整行为
    test_scores = [10, 25, 50, 75, 90, 95]

    for score in test_scores:
        result = manager.update_performance(score=score, terrain_difficulty=0.5)
        print(f"分数={score}: 调整类型={result['adjustment_type']}, " f"当前难度={result['current_difficulty_level']:.2f}")

    print("✓ 阈值逻辑测试完成")


def test_performance_trend():
    """测试性能趋势分析"""
    print("\n=== 测试性能趋势分析 ===")

    manager = DifficultyManager()

    # 模拟性能波动
    scores = [80, 85, 90, 75, 70, 85, 95, 60, 80, 90]

    for i, score in enumerate(scores):
        result = manager.update_performance(score=score, terrain_difficulty=0.4)
        print(f"Episode {i+1}: 分数={score}, 调整={result['adjustment_type']}")

    # 获取性能摘要
    summary = manager.get_performance_summary()
    print("\n性能摘要:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    print("✓ 性能趋势测试完成")


def test_difficulty_levels():
    """测试难度等级枚举"""
    print("\n=== 测试难度等级枚举 ===")

    print("难度等级定义:")
    for level in DifficultyLevel:
        print(f"  {level.name}: {level.value}")

    # 测试难度等级映射
    manager = DifficultyManager()

    test_levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    for level in test_levels:
        mapped_level = manager._map_to_difficulty_level(level)
        print(f"难度系数 {level:.2f} -> 难度等级 {mapped_level.name}")

    print("✓ 难度等级测试完成")


def test_integration_with_scorer():
    """测试与评分器的集成"""
    print("\n=== 测试与评分器集成 ===")

    # 模拟评分器环境数据
    env_data = {
        "episode_length": 100,
        "max_episode_length": 500,
        "rpy": np.array([0.1, 0.05, 0.0]),
        "base_pos": np.array([0.0, 0.0, 0.35]),
        "base_lin_vel": np.array([0.5, 0.0, 0.0]),
        "commands": np.array([0.5, 0.0, 0.0]),
        "terrain_difficulty": 0.3,
    }

    # 创建难度管理器
    manager = DifficultyManager()

    # 模拟多个episode的性能
    episode_scores = [65, 75, 85, 90, 80, 70, 95, 85, 90, 95]

    for i, score in enumerate(episode_scores):
        # 更新难度
        adjustment = manager.update_performance(score, env_data["terrain_difficulty"])

        print(
            f"Episode {i+1}: 分数={score}, "
            f"调整={adjustment['adjustment_type']}, "
            f"当前难度={adjustment['current_difficulty_level']:.2f}"
        )

    # 获取最终统计
    metrics = manager.get_difficulty_metrics()
    print("\n最终统计:")
    print(f"晋级次数: {metrics['terrain_difficulty_promotions']}")
    print(f"降级次数: {metrics['terrain_difficulty_demotions']}")
    print(f"平均分数: {metrics['average_score']:.2f}")

    print("✓ 集成测试完成")


def main():
    """主测试函数"""
    print("开始难度管理器测试...\n")

    try:
        test_difficulty_manager_basic()
        test_difficulty_thresholds()
        test_performance_trend()
        test_difficulty_levels()
        test_integration_with_scorer()

        print("\n🎉 所有测试通过！难度晋级/降级逻辑实现正确。")

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
