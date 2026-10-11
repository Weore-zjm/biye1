"""在人工合成数据上核对候选公式的数值边界与梯度方向。

这不是电子鼻训练实验；只检查推导的实现含义，不证明迁移性能。
"""

from pathlib import Path
import json
import math
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent


def boost(t, kappa=0.5):
    """中等偏移增强，理论范围为[1,1+kappa]。"""
    return 1 + kappa * t * torch.exp(1 - t)


def structure(h, prototypes, radius, margin, delta=0.2):
    """测试所属类别为0时的容忍带与异类间隔。"""
    distance = ((h[:, None, :] - prototypes[None, :, :]) ** 2).sum(-1)
    outside = (distance[:, 0] - radius).clamp_min(0)
    violation = (margin + distance[:, 0] - distance[:, 1:].min(1).values).clamp_min(0)
    return F.huber_loss(outside, torch.zeros_like(outside), delta=delta, reduction="mean") + F.huber_loss(violation, torch.zeros_like(violation), delta=delta, reduction="mean")


def main():
    """每项检查失败即停止，结果另存JSON。"""
    checks = []

    def check(name, condition, evidence):
        if not bool(condition):
            raise AssertionError(name)
        checks.append({"检查": name, "通过": True, "证据": evidence})

    t = torch.linspace(0, 100, 10001, dtype=torch.float64)
    value = boost(t)
    check("非单调增强有界", value.min() >= 1 and value.max() <= 1.5 + 1e-12,
          {"最小": value.min().item(), "最大": value.max().item(), "t=1": boost(torch.tensor(1.)).item()})
    check("极端偏移不获得最大增强", boost(torch.tensor(20.)).item() < boost(torch.tensor(1.)).item(),
          {"t=20": boost(torch.tensor(20.)).item()})

    # 组内归一化会把很小的同权值抵消，所以验证覆盖系数保留整体衰减。
    small = torch.full((4,), 1e-6, dtype=torch.float64)
    normalised = small / small.sum()
    coverage = small.mean()
    local = coverage * (normalised * torch.full((4,), math.log(2), dtype=torch.float64)).sum()
    check("低可靠整组保持衰减", local.item() < 1e-5,
          {"归一化权重": normalised.tolist(), "覆盖后loss": local.item()})

    # 在无激活类别时先跳过分母，返回挂在图上的零，避免NaN。
    logits = torch.tensor([0., 1.], requires_grad=True)
    zero = logits.sum() * 0
    zero.backward()
    check("无有效类别返回零且梯度为零", torch.isfinite(zero) and torch.equal(logits.grad, torch.zeros_like(logits)),
          {"loss": zero.item(), "gradient": logits.grad.tolist()})

    # 类内分别求平均再按类别等权，可排除纯计数变化的贡献；类别支持不变。
    s0, s1 = torch.tensor([0.2, 0.3]), torch.tensor([0.6, 0.5])
    before = (s0.mean() + s1.mean()) / 2
    after = (s0.repeat(10).mean() + s1.mean()) / 2
    check("类别组内归一化不受纯重复计数影响", torch.allclose(before, after),
          {"原值": before.item(), "重复后": after.item()})

    proto = torch.tensor([[1., 0.], [-1., 0.]])
    inside = torch.tensor([[1., 0.]], requires_grad=True)
    penalty = structure(inside, proto, radius=0.2, margin=0.2)
    penalty.backward()
    check("容忍带内且有间隔不继续收缩", penalty == 0 and torch.equal(inside.grad, torch.zeros_like(inside)),
          {"loss": penalty.item(), "gradient": inside.grad.tolist()})
    outside = torch.tensor([[0., 1.]], requires_grad=True)
    loss = structure(outside, proto, radius=0.2, margin=0.2)
    loss.backward()
    check("越界及异类间隔违反产生梯度", loss > 0 and torch.isfinite(outside.grad).all() and outside.grad.norm() > 0,
          {"loss": loss.item(), "gradient": outside.grad.tolist()})

    # 熵正确符号：均匀概率熵较大，尖锐概率熵较小。
    uniform = torch.full((6,), 1 / 6)
    sharp = torch.tensor([0.95] + [0.01] * 5)
    hu = -(uniform * uniform.log()).sum()
    hs = -(sharp * sharp.log()).sum()
    check("标准熵为非负且确定预测熵更低", 0 <= hs < hu,
          {"均匀熵": hu.item(), "尖锐熵": hs.item()})

    # 域样本不等量时需要按域平衡，而不是直接看普通accuracy。
    source_correct, target_correct = 100, 0
    raw_acc = (source_correct + target_correct) / 120
    balanced = 0.5 * (source_correct / 100 + target_correct / 20)
    check("域恒猜来源的平衡机会水平为50%", balanced == 0.5 and raw_acc != 0.5,
          {"普通accuracy": raw_acc, "平衡accuracy": balanced})

    # 代码正号加GRL与概念域负号对应，不能再次反转。
    domain_gradient = torch.tensor([2., -3.])
    alpha, beta_d = 0.7, 0.3
    feature_gradient = -alpha * beta_d * domain_gradient
    check("GRL域特征梯度反号并缩放", torch.allclose(feature_gradient, torch.tensor([-0.42, 0.63])),
          {"特征器域梯度": feature_gradient.tolist()})

    # RCW批评器最大化来源减目标差；学生应沿相反方向最小化差。
    w = torch.tensor(0.5, requires_grad=True)
    diff = w * (torch.tensor(2.) - torch.tensor(1.))
    (-diff).backward()
    check("批评器梯度下降增加来源减目标差", w.grad.item() == -1,
          {"批评器loss梯度": w.grad.item()})

    result = {"性质": "合成数值与公式方向核验，不是数据集性能测试", "总数": len(checks),
              "通过数": len(checks), "检查": checks}
    (OUT / "公式数值核验.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(checks)}项公式核验通过；不代表真实漂移补偿有效。")


if __name__ == "__main__":
    main()
