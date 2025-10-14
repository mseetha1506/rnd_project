from torch import nn 


# Squeeze-and-Excitation Block
class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        scale = self.se(x).unsqueeze(-1).unsqueeze(-1)
        return x * scale



class TinyVGG_SE(nn.Module):
    def __init__(self, input_channels: int = 3, hidden_units: int = 32,
                 output_classes: int = 6, dropout_rate: float = 0.2):
        super().__init__()
        activation = nn.SiLU()

        # --- Helper function to create convolutional blocks ---
        def conv_block(in_c, out_c, use_1x1=False, pool_type="max"):
            layers = [
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                activation,
                nn.Conv2d(out_c, out_c, 1 if use_1x1 else 3, padding=0 if use_1x1 else 1),
                nn.BatchNorm2d(out_c),
                activation,
                SEBlock(out_c)
            ]
            if pool_type == "max":
                layers.append(nn.MaxPool2d(2))
            elif pool_type == "avg":
                layers.append(nn.AdaptiveAvgPool2d((1, 1)))
            layers.append(nn.Dropout(dropout_rate))
            return nn.Sequential(*layers)

        # --- Feature Extractor
        self.conv_block_1 = conv_block(input_channels, hidden_units)                           # 3 → 32
        self.conv_block_2 = conv_block(hidden_units, hidden_units * 3 // 2)                    # 32 → 48
        self.conv_block_3 = conv_block(hidden_units * 3 // 2, hidden_units * 2, use_1x1=True)  # 48 → 64
        self.conv_block_4 = conv_block(hidden_units * 2, hidden_units * 3, pool_type="avg")    # 64 → 96

        # --- Classifier ---
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_units * 3, hidden_units),
            activation,
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_units, output_classes)
        )

    def forward(self, x):
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        x = self.conv_block_3(x)
        x = self.conv_block_4(x)
        x = self.classifier(x)
        return x
