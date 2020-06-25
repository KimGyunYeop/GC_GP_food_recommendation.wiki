## **System Flow**
![SystemFlow](https://user-images.githubusercontent.com/44634710/85506597-a5384a00-b62b-11ea-93b7-02bc7be5dc68.png)

### **1. Data Crawling**  
Crawl review data of 60 stores in Yogiyo and format dataset to our model.

    main_url= "https://www.yogiyo.co.kr/api/v1/reviews/"
    store_list = store_data["ID"]
    store_name = store_data["storeName"]
    review_count = store_data["reviews"]
    falut = store_data["event"]
    sub_url = "/?count=10&only_photo_review=false&page={}&sort=time"

    data = 0
    store_index = 0
    for store_id,store_name_i,falut in zip(store_list,store_name,falut):
        print(store_id)
        review = []
        for i in range(1,int(review_count[store_index]/20)+1):
            url = main_url+str(store_id)+sub_url.format(str(i))
            html = requests.get(url)
            json_data = html.json()
            for j in range(len(json_data)):
                json_data[j]["store_name"] = store_name_i
                json_data[j]["fault"] = falut

            review.extend(json_data)
        if store_index == 0:
            data = pd.DataFrame(review)
        else:
            data = pd.concat([data,pd.DataFrame(review)],ignore_index=True)
        store_index += 1
### **2. Data Cleaning**
Data cleaning with BERT or RNN classifier.  
BERT Classifier Model   

class BERTClassifier(nn.Module):
    def __init__(self,
                 bert,
                 hidden_size=768,
                 num_classes=2,
                 dr_rate=None,
                 params=None):
        super(BERTClassifier, self).__init__()
        self.bert = bert
        self.dr_rate = dr_rate

        self.classifier = nn.Linear(hidden_size, num_classes)
        if dr_rate:
            self.dropout = nn.Dropout(p=dr_rate)

    def gen_attention_mask(self, token_ids, valid_length):
        attention_mask = torch.zeros_like(token_ids)
        for i, v in enumerate(valid_length):
            attention_mask[i][:v] = 1
        return attention_mask.float()

    def forward(self, token_ids, valid_length, segment_ids):
        attention_mask = self.gen_attention_mask(token_ids, valid_length)

        _, pooler = self.bert(input_ids=token_ids, token_type_ids=segment_ids.long(),
                              attention_mask=attention_mask.float().to(token_ids.device))
        if self.dr_rate:
            out = self.dropout(pooler)
        return self.classifier(out)

* Training   

    for e in range(num_epochs):
        train_acc = 0.0
        test_acc = 0.0
        model.train()
        for batch_id, (token_ids, valid_length, segment_ids, label) in enumerate(tqdm(train_dataloader)):
            optimizer.zero_grad()
            token_ids = token_ids.long().to(device)
            segment_ids = segment_ids.long().to(device)
            valid_length = valid_length
            label = label.long().to(device)
            out = model(token_ids, valid_length, segment_ids)
            loss = loss_fn(out, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()  # Update learning rate schedule
            train_acc += calc_accuracy(out, label)
            if batch_id % log_interval == 0:
                print("epoch {} batch id {} loss {} train acc {}".format(e + 1, batch_id + 1, loss.data.cpu().numpy(),
                                                                         train_acc / (batch_id + 1)))
        print("epoch {} train acc {}".format(e + 1, train_acc / (batch_id + 1)))
        model.eval()
        for batch_id, (token_ids, valid_length, segment_ids, label) in enumerate(tqdm(test_dataloader)):
            token_ids = token_ids.long().to(device)
            segment_ids = segment_ids.long().to(device)
            valid_length = valid_length
            label = label.long().to(device)
            out = model(token_ids, valid_length, segment_ids)
            test_acc += calc_accuracy(out, label)
        print("epoch {} test acc {} | best acc {}".format(e + 1, test_acc / (batch_id + 1), best_acc / (batch_id + 1)))
        if best_acc < test_acc:
            print("new_recode")
            best_acc = test_acc
            best_epoch = e
            best_param = model.state_dict()

### **3. Recommendation**  
    data_train = pd.read_excel(train_path,index_col=0, converters = {"id":np.int32})
    data_test = pd.read_excel(test_path,index_col=0, converters = {"id":np.int32})
    data_all = pd.concat([data_train,data_test])

    if cleaning_train:
        data_train = data_train[data_train["fault"] == 1]
    if cleaning_test:
        data_test = data_test[data_test["fault"] == 1]

    foods_items = max(np.array(list(map(np.int32,data_all["menu_id"]))))+1
    num_user = max(np.array(list(map(np.int32,data_all["id"]))))+100
    for data,name in zip((data_train,data_test),("train","test")):
      data["time"] = pd.to_datetime(data["time"])
      data = data.sort_values(by=['time'], axis=0)
      timeStamps = np.arange(len(data))
      ids = np.array(list(map(np.int32,data["id"])))
      foods = np.array(list(map(np.int32,data["menu_id"])))
      ratings = np.array(list(map(np.float32,data["rating"])))
      dataset = Interactions(user_ids=ids,item_ids=foods,ratings=ratings,num_users=int(num_user),num_items=int(foods_items),timestamps=timeStamps)
  
      if name == "test":
        dataset_test = dataset
      elif name == "train":
        dataset_train = dataset
    
    if model_mode.lower() == "ifm":
        model = ImplicitFactorizationModel(n_iter=n_iter)
    if model_mode.lower() == "efm":
        model = ExplicitFactorizationModel(n_iter=n_iter)
    if model_mode.lower() == "cnn":
        net = CNNNet(num_items=int(foods_items))
        model = ImplicitSequenceModel(n_iter=n_iter, use_cuda=torch.cuda.is_available(), representation=net)
    
    model.fit(dataset_train)

    with open(save_file, 'wb') as f:
        pickle.dump(model, f, pickle.HIGHEST_PROTOCOL)

    if model_mode.lower() == "cnn":
        mrr = sequence_mrr_score(model, dataset_test)
    else:
        mrr = mrr_score(model, dataset_test)
    
    print("mrr = ",len(mrr))
    print("mean mrr = ",sum(mrr)/len(mrr))
    rank = 1/(sum(mrr)/len(mrr))
    print("average rank = ",rank)