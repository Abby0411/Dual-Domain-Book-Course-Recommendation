import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv, Linear
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

class ImprovedCrossDomainRecommender:
    def __init__(self, embedding_model='all-MiniLM-L6-v2', similarity_threshold=0.4):
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.model_sbert = SentenceTransformer(embedding_model)
        self.model = None
        self.data = None
        self.scaler = StandardScaler()
        self.book_id_map = {}
        self.course_id_map = {}
        self.user_id_map = {}

    def clean_title(self, text):
        import re
        if pd.isna(text) or not isinstance(text, str):
            return ""
        text = re.sub(r'[^\w\s]', ' ', str(text))
        return " ".join(text.split()).strip().lower()

    def extract_features(self, books, courses):
        print("Extracting enhanced features...")
        books['enhanced_features'] = (
            books['title'].apply(self.clean_title) + " " +
            books['authors'].fillna("").apply(self.clean_title)
        )
        courses['enhanced_features'] = (
            courses['course_title'].apply(self.clean_title) + " " +
            courses['course_organization'].fillna("").apply(self.clean_title)
        )
        books['categories'] = self.extract_book_categories(books)
        courses['categories'] = self.extract_course_categories(courses)
        books['final_features'] = books['enhanced_features'] + " " + books['categories']
        courses['final_features'] = courses['enhanced_features'] + " " + courses['categories']
        return books, courses

    def extract_book_categories(self, books):
        categories = []
        for _, book in books.iterrows():
            title = str(book['title']).lower()
            category_terms = []
            # Example categories; can extend and tune accordingly
            if any(term in title for term in ['harry potter', 'lord of rings', 'game of thrones', 'tirukural', 'Ramayanam']):
                category_terms.append('fantasy fiction')
            elif any(term in title for term in ['murder', 'detective', 'crime', 'mystery']):
                category_terms.append('mystery crime')
            elif any(term in title for term in ['love', 'romance', 'heart']):
                category_terms.append('romance')
            elif any(term in title for term in ['science fiction', 'sci-fi', 'space', 'future']):
                category_terms.append('science fiction')
            elif any(term in title for term in ['business', 'management', 'leadership', 'strategy', 'bitcoin', 'cryptocurrency']):
                category_terms.append('business management')
            elif any(term in title for term in ['psychology', 'mind', 'behavior', 'cognitive']):
                category_terms.append('psychology')
            elif any(term in title for term in ['history', 'war', 'ancient', 'historical']):
                category_terms.append('history')
            elif any(term in title for term in ['science', 'physics', 'chemistry', 'biology']):
                category_terms.append('science')
            elif any(term in title for term in ['computer', 'programming', 'algorithm', 'data' ,'data structures']):
                category_terms.append('computer science programming')
            elif any(term in title for term in ['math', 'statistics', 'calculus', 'algebra']):
                category_terms.append('mathematics')

            categories.append(' '.join(category_terms) if category_terms else 'general')
        return categories

    def extract_course_categories(self, courses):
        categories = []
        for _, course in courses.iterrows():
            title = str(course['course_title']).lower()
            category_terms = []
            if any(term in title for term in ['data science', 'machine learning', 'ai', 'artificial intelligence']):
                category_terms.append('data science machine learning')
            elif any(term in title for term in ['programming', 'python', 'java', 'software', 'computer', 'cloud', 'computing']):
                category_terms.append('computer science programming')
            elif any(term in title for term in ['web', 'html', 'css', 'javascript', 'frontend', 'backend']):
                category_terms.append('web development')
            elif any(term in title for term in ['business', 'management', 'marketing', 'finance', 'strategy', 'bitcoin', 'cyptocurrency']):
                category_terms.append('business management')
            elif any(term in title for term in ['entrepreneur', 'startup', 'innovation']):
                category_terms.append('entrepreneurship')
            elif any(term in title for term in ['medicine', 'health', 'biology', 'anatomy', 'medical']):
                category_terms.append('health medicine')
            elif any(term in title for term in ['psychology', 'behavior', 'cognitive', 'mental']):
                category_terms.append('psychology')
            elif any(term in title for term in ['physics', 'chemistry', 'science', 'research']):
                category_terms.append('science')
            elif any(term in title for term in ['history', 'literature', 'philosophy', 'art', 'culture']):
                category_terms.append('humanities arts')
            elif any(term in title for term in ['language', 'english', 'writing', 'communication', 'tirukural', 'ramayanam', 'mahabharatham']):
                category_terms.append('language communication')

            categories.append(' '.join(category_terms) if category_terms else 'general')
        return categories

    def create_improved_embeddings(self, books, courses):
        print("Creating improved embeddings...")
        book_texts = books['final_features'].tolist()
        course_texts = courses['final_features'].tolist()
        book_emb = self.model_sbert.encode(book_texts, show_progress_bar=True, batch_size=32)
        course_emb = self.model_sbert.encode(course_texts, show_progress_bar=True, batch_size=32)
        book_emb = book_emb / np.linalg.norm(book_emb, axis=1, keepdims=True)
        course_emb = course_emb / np.linalg.norm(course_emb, axis=1, keepdims=True)
        return torch.tensor(book_emb, dtype=torch.float32), torch.tensor(course_emb, dtype=torch.float32)

    def create_better_cross_domain_edges(self, books, courses):
        print("Creating improved cross-domain edges...")
        book_emb, course_emb = self.create_improved_embeddings(books, courses)
        similarity_matrix = torch.matmul(book_emb, course_emb.T).numpy()
        edges = []
        for i in range(len(books)):
            for j in range(len(courses)):
                sim_score = similarity_matrix[i, j]
                book_cat = books.iloc[i]['categories']
                course_cat = courses.iloc[j]['categories']
                category_bonus = 0
                if book_cat != 'general' and course_cat != 'general':
                    book_words = set(book_cat.split())
                    course_words = set(course_cat.split())
                    if book_words.intersection(course_words):
                        category_bonus = 0.2
                final_score = sim_score + category_bonus
                if final_score > self.similarity_threshold:
                    edges.append({'bookID': i, 'courseID': j, 'similarity': final_score})
        return pd.DataFrame(edges), book_emb, course_emb

    def load_process(self, books_path="books.csv", courses_path="coursea_data.csv"):
        print("Loading and processing data...")
        books = pd.read_csv(books_path, on_bad_lines='skip', engine='python')
        courses = pd.read_csv(courses_path, on_bad_lines='skip', engine='python')
        books['title'] = books['title'].fillna("")
        books['authors'] = books['authors'].fillna("")
        courses['course_title'] = courses['course_title'].fillna("")
        courses['course_organization'] = courses['course_organization'].fillna("")
        books, courses = self.extract_features(books, courses)
        books['bookID'] = range(len(books))
        courses['courseID'] = range(len(courses))
        edges, book_emb, course_emb = self.create_better_cross_domain_edges(books, courses)

        self.books = books
        self.courses = courses
        self.edges_bc = edges
        self.book_emb = book_emb
        self.course_emb = course_emb
        self.book_id_map = {bid: i for i, bid in enumerate(books['bookID'])}
        self.course_id_map = {cid: i for i, cid in enumerate(courses['courseID'])}
        print(f"Processed {len(books)} books and {len(courses)} courses.")
        print(f"Created {len(edges)} high-quality cross-domain edges.")
        return books, courses

    def simulate_user_interactions(self, num_users=300):
        print("Simulating user interactions...")
        np.random.seed(42)
        user_book_edges = []
        user_course_edges = []
        for user_id in range(num_users):
            bnum = np.random.randint(5, 12)
            cnum = np.random.randint(2, 6)
            book_ids = np.random.choice(self.books['bookID'], bnum, replace=False)
            course_ids = np.random.choice(self.courses['courseID'], cnum, replace=False)
            user_book_edges.extend([{'userID': user_id, 'bookID': b} for b in book_ids])
            user_course_edges.extend([{'userID': user_id, 'courseID': c} for c in course_ids])
        self.edges_ub = pd.DataFrame(user_book_edges)
        self.edges_uc = pd.DataFrame(user_course_edges)
        self.user_id_map = {uid: i for i, uid in enumerate(range(num_users))}
        print(f"Simulated interactions for {num_users} users.")

    def build_hetero_graph(self):
        print("Building heterogeneous graph...")
        book_emb = self.book_emb
        course_emb = self.course_emb
        user_emb = torch.randn(len(self.user_id_map), 64) * 0.1
        self.data = HeteroData()
        self.data['book'].x = book_emb
        self.data['course'].x = course_emb
        self.data['user'].x = user_emb

        if len(self.edges_ub) > 0:
            self.data['user', 'reads', 'book'].edge_index = torch.tensor([
                [self.user_id_map[u] for u in self.edges_ub['userID']],
                [self.book_id_map[b] for b in self.edges_ub['bookID']]
            ], dtype=torch.long)
            self.data['book', 'rev_reads', 'user'].edge_index = self.data['user', 'reads', 'book'].edge_index.flip(0)
        if len(self.edges_uc) > 0:
            self.data['user', 'takes', 'course'].edge_index = torch.tensor([
                [self.user_id_map[u] for u in self.edges_uc['userID']],
                [self.course_id_map[c] for c in self.edges_uc['courseID']]
            ], dtype=torch.long)
            self.data['course', 'rev_takes', 'user'].edge_index = self.data['user', 'takes', 'course'].edge_index.flip(0)
        if len(self.edges_bc) > 0:
            self.data['book', 'related', 'course'].edge_index = torch.tensor([
                [self.book_id_map[b] for b in self.edges_bc['bookID']],
                [self.course_id_map[c] for c in self.edges_bc['courseID']]
            ], dtype=torch.long)
            self.data['course', 'related', 'book'].edge_index = torch.tensor([
                [self.course_id_map[c] for c in self.edges_bc['courseID']],
                [self.book_id_map[b] for b in self.edges_bc['bookID']]
            ], dtype=torch.long)
        for node_type in self.data.node_types:
            nnodes = self.data[node_type].num_nodes
            self.data[node_type, 'self_loop', node_type].edge_index = torch.stack([
                torch.arange(nnodes),
                torch.arange(nnodes)
            ])
        print("Checking node features:")
        for node_type in self.data.node_types:
            feat = self.data[node_type].x
            if feat is None:
                print(f"Node {node_type} has no features!")
            else:
                print(f"Node {node_type}: {feat.shape}")

        print(f"Graph has {len(self.data.node_types)} node types and {len(self.data.edge_types)} edge types.")

    def train(self, epochs=30, lr=0.001):
        print("Training model...")
        self.model = ImprovedHGNN(
            hidden_channels=256,
            out_channels=128,
            node_types=self.data.node_types,
            edge_types=self.data.edge_types,
            input_dim=384
        )
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            out = self.model(self.data.x_dict, self.data.edge_index_dict)
            loss = 0.
            if len(self.edges_bc) > 0:
                book_emb = out['book']
                course_emb = out['course']
                pos_book = torch.tensor([self.book_id_map[b] for b in self.edges_bc['bookID']])
                pos_course = torch.tensor([self.course_id_map[c] for c in self.edges_bc['courseID']])
                pos_score = (book_emb[pos_book] * course_emb[pos_course]).sum(dim=1)
                neg_book = torch.randint(0, len(self.book_emb), (len(pos_book),))
                neg_course = torch.randint(0, len(self.course_emb), (len(pos_course),))
                neg_score = (book_emb[neg_book] * course_emb[neg_course]).sum(dim=1)
                loss = F.margin_ranking_loss(pos_score, neg_score, torch.ones_like(pos_score), margin=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if (epoch+1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        print("Training completed!")

    def recommend(self, query, top_k=5):
        matches_book = self.books[self.books['title'].str.contains(query, case=False, na=False)]
        if not matches_book.empty:
            book_idx = matches_book.index[0]
            with torch.no_grad():
                out = self.model(self.data.x_dict, self.data.edge_index_dict)
                book_emb = out['book'][book_idx]
                course_emb = out['course']
                sims = torch.matmul(course_emb, book_emb)
                top_scores, top_indices = sims.topk(top_k, largest=True)
                results = []
                for i, idx in enumerate(top_indices):
                    c = self.courses.loc[idx.item()]
                    results.append({
                        "type": "course",
                        "title": c['course_title'],
                        "organization": c.get('course_organization', 'Unknown'),
                        "score": round(top_scores[i].item(), 4)
                    })
                return results

        matches_course = self.courses[self.courses['course_title'].str.contains(query, case=False, na=False)]
        if not matches_course.empty:
            course_idx = matches_course.index[0]
            with torch.no_grad():
                out = self.model(self.data.x_dict, self.data.edge_index_dict)
                course_emb = out['course'][course_idx]
                book_emb = out['book']
                sims = torch.matmul(book_emb, course_emb)
                top_scores, top_indices = sims.topk(top_k, largest=True)
                results = []
                for i, idx in enumerate(top_indices):
                    b = self.books.loc[idx.item()]
                    results.append({
                        "type": "book",
                        "title": b['title'],
                        "authors": b.get('authors', 'Unknown'),
                        "score": round(top_scores[i].item(), 4)
                    })
                return results
        return []

class ImprovedHGNN(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels, node_types, edge_types, input_dim):
        super().__init__()
        self.input_lin = torch.nn.ModuleDict()
        for nt in node_types:
            if nt in ['book', 'course']:
                self.input_lin[nt] = Linear(input_dim, hidden_channels)
            else:
                self.input_lin[nt] = Linear(64, hidden_channels)

        conv1_dict = {}
        conv2_dict = {}
        for et in edge_types:
            conv1_dict[et] = SAGEConv(hidden_channels, hidden_channels)
            conv2_dict[et] = SAGEConv(hidden_channels, out_channels)

        self.conv1 = HeteroConv(conv1_dict, aggr='mean')
        self.conv2 = HeteroConv(conv2_dict, aggr='mean')

        self.bn = torch.nn.ModuleDict()
        for nt in node_types:
            self.bn[nt] = torch.nn.BatchNorm1d(hidden_channels)

        self.final_lin = torch.nn.ModuleDict()
        for nt in node_types:
            self.final_lin[nt] = Linear(out_channels, out_channels)

    def forward(self, x_dict, edge_index_dict):
        x_dict = {nt: self.input_lin[nt](x) for nt, x in x_dict.items()}
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {nt: self.bn[nt](x) for nt, x in x_dict.items()}
        x_dict = {nt: F.relu(x) for nt, x in x_dict.items()}
        x_dict = {nt: F.dropout(x, p=0.3, training=self.training) for nt, x in x_dict.items()}
        x_dict = self.conv2(x_dict, edge_index_dict)
        for nt in x_dict:
            x = self.final_lin[nt](x_dict[nt])
            x_dict[nt] = F.normalize(x, p=2, dim=-1)
        return x_dict


def evaluate_hit_ndcg(recommender, k=10):
    test_pairs = list(zip(recommender.edges_bc['bookID'], recommender.edges_bc['courseID']))
    if not test_pairs:
        print("No edges available for evaluation.")
        return 0.0, 0.0

    hit_rates = []
    ndcgs = []

    recommender.model.eval()
    with torch.no_grad():
        out = recommender.model(recommender.data.x_dict, recommender.data.edge_index_dict)
        book_embs = out['book']
        course_embs = out['course']

        for b_idx, true_c_idx in test_pairs[:100]:
            sims = torch.matmul(book_embs[b_idx], course_embs.T)
            top_indices = torch.topk(sims, k).indices.tolist()
            hit = int(true_c_idx in top_indices)
            hit_rates.append(hit)
            if hit:
                rank = top_indices.index(true_c_idx) + 1
                ndcg = 1 / np.log2(rank + 1)
            else:
                ndcg = 0.0
            ndcgs.append(ndcg)
    hr_val = np.mean(hit_rates)
    ndcg_val = np.mean(ndcgs)
    print(f"Hit Rate@{k}: {hr_val:.4f}")
    print(f"NDCG@{k}: {ndcg_val:.4f}")
    return hr_val, ndcg_val


if __name__ == "__main__":
    recommender = ImprovedCrossDomainRecommender()
    recommender.load_process()
    recommender.simulate_user_interactions()
    recommender.build_hetero_graph()
    recommender.train()
    print("\nExample recommendations:")

    while True:
        choice = input("\nChoose recommendation:\n1: Courses for a Book\n2: Books for a Course\nq: Quit\nEnter choice: ").strip()
        if choice == 'q':
            print("Exiting...")
            break
        elif choice == '1':
            book = input("Enter book title: ").strip()
            results = recommender.recommend(book)
            print("\nTop recommended courses:")
            for r in results:
                if r['type'] == 'course':
                    print(f"{r['title']} (by {r['organization']}) - Score: {r['score']}")
        elif choice == '2':
            course = input("Enter course title: ").strip()
            results = recommender.recommend(course)
            print("\nTop recommended books:")
            for r in results:
                if r['type'] == 'book':
                    print(f"{r['title']} (by {r['authors']}) - Score: {r['score']}")
        else:
            print("Invalid choice. Please enter 1, 2, or q.")
