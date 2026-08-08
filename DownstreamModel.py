import torch
import torch.nn as nn

# Method: Cat + Co + Avg + Cat (cấu hình tốt nhất của paper).
#   Co  = co-occurrence pooling (ma trận Gram X·Xᵀ của các vector embedding)
#   Avg = mean(input_l) trên các lớp LLM
#   Cat = concat(Gram, Avg)
# Bản này tổng quát hoá theo shape (không hardcode 4096/1024/5/4145 như bản gốc);
# với L=5, E=2, Dl=4096, D=1024 thì forward khớp bit-for-bit code gốc (fc1 in=4145).


class DownstreamModel(nn.Module):
    def __init__(self, class_num, sigma, n_layers=5, llm_dim=4096,
                 encoder_dims=(1024, 1024), proj_dim=1024):
        super(DownstreamModel, self).__init__()
        self.SIGMA = sigma
        self.n_layers = n_layers

        # Nén từng lớp LLM: Dl -> D
        self.compress_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.compress_layers.append(nn.Sequential(
                nn.Linear(llm_dim, proj_dim),
                nn.ReLU(),
                nn.Dropout(0.5),
            ))

        # Chiếu encoder về D. Nếu Dej == D (BERT/RoBERTa-large = 1024) -> Identity,
        # giữ forward khớp hệt code gốc (không thêm tham số).
        self.enc_proj = nn.ModuleList([
            nn.Linear(d, proj_dim) if d != proj_dim else nn.Identity()
            for d in encoder_dims
        ])

        n_vec = n_layers + len(encoder_dims)          # gốc: 5 + 2 = 7
        gram_dim = n_vec * n_vec                       # gốc: 49
        self.fc1 = nn.Linear(gram_dim + llm_dim, proj_dim)   # gốc: 49 + 4096 = 4145
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(proj_dim, 256)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, class_num)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, input_l, encoder_reps):
        # input_l: [B, L, Dl]; encoder_reps: list các [B, Dej]
        batch_size = input_l.shape[0]

        vecs = []
        for i in range(self.n_layers):
            vecs.append(self.compress_layers[i](input_l[:, i, :]))
        for proj, rep in zip(self.enc_proj, encoder_reps):
            vecs.append(proj(rep))
        x = torch.stack(vecs, dim=1)                  # [B, n_vec, D]

        # Co-occurrence pooling: X · X^T
        gram = torch.matmul(x, x.transpose(1, 2))     # [B, n_vec, n_vec]
        gram = gram.reshape(batch_size, -1)
        # PN func
        gram = 2 * torch.sigmoid(self.SIGMA * gram) - 1

        a = torch.mean(input_l, dim=1)                # [B, Dl]  (Avg)
        out = torch.cat([gram, a], dim=1)             # (Cat)

        out = self.fc1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        out = self.fc3(out)
        out = self.softmax(out)
        return out


if __name__ == '__main__':
    # Self-test không cần model thật: kiểm tra tổng quát hoá khớp cấu hình gốc.
    model = DownstreamModel(class_num=2, sigma=1.0, n_layers=5, llm_dim=4096,
                            encoder_dims=[1024, 1024], proj_dim=1024)
    assert model.fc1.in_features == 4145, model.fc1.in_features
    input_l = torch.randn(3, 5, 4096)
    encs = [torch.randn(3, 1024), torch.randn(3, 1024)]
    out = model(input_l, encs)
    assert out.shape == (3, 2), out.shape
    print("DownstreamModel self-test OK: fc1.in_features=4145, output", tuple(out.shape))
