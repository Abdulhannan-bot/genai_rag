import torch
import torch.nn as nn

# layer = nn.Linear(10,5)


# x = torch.tensor([[3.0, 2.0, 1.0, 80.0, 112.0, 45.0, 0.3, 0.5, 9.0, 14.0]])
# y = layer(x)

# print(y)

# for name, param in layer.named_parameters():
#     print(name)
#     print(param)

# total_parameters = sum(
#     p.numel() for p in layer.parameters()
# )

# print(total_parameters)


class NormalLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

        self.linear = nn.Linear(
            in_features,
            out_features
        )

    def forward(self, x):
        return self.linear(x)

layer = NormalLinear(1000, 1000)

print(sum(p.numel() for p in layer.parameters()))


###################################################################################################

class LoRALinear(nn.Module):

    def __init__(self, in_feature, out_feature, rank=4, alpha=8):
        super().__init__()

        self.linear = nn.Linear(
            in_feature,
            out_feature
        )

        for param in self.linear.parameters():
            param.requires_grad = False

        self.A = nn.Parameter(
            torch.randn(rank, in_feature)*0.01
        )

        self.B = nn.Parameter(
            torch.zeros(out_feature, rank)
        )

        self.scaling = alpha/rank


    def forward(self, x):
        original_output = self.linear(x)

        lora_output = (
            x @ self.A.T @ self.B.T
        )

        return (
            original_output + self.scaling*lora_output
        )

model = LoRALinear(
    in_feature=1000,
    out_feature=1000,
    rank=4,
    alpha=8
)

print(model)

x = torch.randn(2,1000)

output = model(x)

print(output.shape)

for name, param in model.named_parameters():

    print(
        name,
        param.numel(),
        param.requires_grad
    )

trainable = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

total = sum(
    p.numel()
    for p in model.parameters()
)

print("Trainable:", trainable)
print("Total:", total)
print("Trainable percentage:", trainable / total * 100)